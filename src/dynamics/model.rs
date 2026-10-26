use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};

use super::carry::{Carry, Posterior, WeightRevision};
use crate::data::{ValidatedBatch, ValidatedTransitionBatch};
use crate::dynamics::config::ResolvedConfig;
use crate::dynamics::core::{Dynamics, DynamicsConfig, StepInputs};
use crate::dynamics::forecast::ForecastLimits;
use crate::dynamics::losses::{DynamicsLosses, Objective};
use crate::dynamics::noise::Noise;
use crate::error::ModelError;

static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);
static REVISION_PREFIX: OnceLock<u64> = OnceLock::new();

fn next_revision() -> WeightRevision {
    use rand::RngExt;

    let prefix = *REVISION_PREFIX.get_or_init(|| rand::rng().random::<u64>());
    let revision =
        checked_next_counter(&NEXT_REVISION).expect("model weight revision counter exhausted");
    WeightRevision((u128::from(prefix) << 64) | u128::from(revision))
}

fn checked_next_counter(counter: &AtomicU64) -> Option<u64> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1)?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(current),
            Err(observed) => current = observed,
        }
    }
}

/// Opaque predictive dynamics model. Parameters stay hidden behind the library boundary.
#[derive(Module, Debug)]
pub struct Model {
    inner: Dynamics,
    #[module(skip)]
    revision: WeightRevision,
    #[module(skip)]
    shape: ModelShape,
}

/// Action-conditioned outputs from one posterior state. Both tensors retain their
/// batch axis: reward is `[B, reward_head_width]`, continuation logit is `[B, 1]`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct TransitionOutputs {
    pub reward: Tensor<2>,
    pub continuation_logit: Tensor<2>,
}

pub use crate::config::Init;

/// A validated transition batch uploaded once to a model's device, for repeated loss evaluation or
/// fitting (for example the same minibatch in every epoch) without re-uploading it. Invalid rows
/// are zeroed and the valid-row mask and reset boundaries are device tensors, exactly as
/// [`Model::losses_transitions`] prepares them on every call. Any model with the same
/// observation and action widths and the same action-schema identity, on the same device,
/// accepts it.
#[derive(Clone, Debug)]
#[must_use]
pub struct PreparedTransitions {
    observations: Tensor<3>,
    actions: Tensor<3>,
    mask: Tensor<2>,
    reset: Tensor<2>,
    valid_rows: usize,
    /// [`crate::data::ActionSchema::semantic_identity_material`] of the batch's schema.
    action_schema: String,
}

impl PreparedTransitions {
    /// Lane count `B`.
    pub fn batch_size(&self) -> usize {
        self.mask.dims()[0]
    }
    /// Step count `T`.
    pub fn steps(&self) -> usize {
        self.mask.dims()[1]
    }
    /// Number of valid rows; at least one.
    pub fn valid_rows(&self) -> usize {
        self.valid_rows
    }
}

#[derive(Debug, Clone)]
pub(super) struct ModelShape {
    pub(super) hidden: usize,
    pub(super) obs: usize,
    pub(super) actions: usize,
    pub(super) groups: usize,
    pub(super) classes: usize,
    pub(super) unimix: f32,
    pub(super) config_identity: String,
    pub(super) config_digest: u128,
    pub(super) resolved: ResolvedConfig,
}

impl Model {
    pub(crate) fn build(
        config: &ResolvedConfig,
        device: &Device,
    ) -> Result<Self, crate::error::ConfigError> {
        check_f32_device(device)?;
        let raw = config.model_config();
        let legacy = Dynamics::new(&raw, device)?;
        Ok(Self::from_resolved(legacy, config, &raw))
    }

    fn from_resolved(inner: Dynamics, config: &ResolvedConfig, raw: &DynamicsConfig) -> Self {
        let identity = config.semantic_fields();
        Self::from_inner(
            inner,
            ModelShape {
                hidden: raw.hidden,
                obs: raw.obs_dim,
                actions: raw.n_actions,
                groups: raw.groups,
                classes: raw.classes,
                unimix: raw.unimix,
                resolved: config.clone(),
                config_identity: identity.carry_json_v1(),
                config_digest: identity.carry_digest_v1(),
            },
        )
    }

    fn from_inner(inner: Dynamics, shape: ModelShape) -> Self {
        Self {
            inner,
            revision: next_revision(),
            shape,
        }
    }

    /// Return the token used to reject recurrent state created before the model's last update.
    ///
    /// Call [`Self::mark_updated`] after changing parameters outside the model's operations.
    pub fn revision(&self) -> WeightRevision {
        self.revision
    }
    /// Mark externally changed weights with a fresh revision, invalidating existing carries and
    /// posteriors for this model.
    pub fn mark_updated(&mut self) {
        self.revision = next_revision();
    }
    #[cfg(feature = "checkpoint")]
    pub fn save_checkpoint(
        &self,
    ) -> Result<crate::snapshot::Checkpoint, crate::error::SnapshotError> {
        let weights = crate::internal::record::save_weights(&self.inner)
            .map_err(crate::error::SnapshotError::Store)?;
        crate::dynamics::snapshot::inference_checkpoint(
            self.revision.0,
            &self.shape.resolved,
            weights,
            crate::dynamics::snapshot::ProducerInput {
                package_version: env!("CARGO_PKG_VERSION").into(),
                burn_version: crate::snapshot::BURN_VERSION.into(),
                features: [
                    (true, "burn/std"),
                    (cfg!(feature = "flex"), "flex"),
                    (cfg!(feature = "training"), "training"),
                    (cfg!(feature = "serde"), "serde"),
                    (cfg!(feature = "checkpoint"), "checkpoint"),
                ]
                .into_iter()
                .filter_map(|(enabled, name)| enabled.then_some(name.to_owned()))
                .collect(),
                backend_device: format!("{:?}", self.device()),
            },
        )
    }

    #[cfg(feature = "checkpoint")]
    pub fn load_checkpoint(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: crate::snapshot::Checkpoint,
    ) -> Result<Self, crate::error::SnapshotError> {
        Self::load_checkpoint_impl(
            config,
            device,
            checkpoint,
            crate::snapshot::SnapshotLimits::default(),
            false,
        )
    }

    /// Load a checkpoint with explicit resource limits and assign a fresh revision.
    #[cfg(feature = "checkpoint")]
    pub fn load_checkpoint_with_limits(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: crate::snapshot::Checkpoint,
        limits: crate::snapshot::SnapshotLimits,
    ) -> Result<Self, crate::error::SnapshotError> {
        Self::load_checkpoint_impl(config, device, checkpoint, limits, false)
    }

    /// Restore a trusted snapshot, including its recorded weight revision.
    ///
    /// A matching saved carry can therefore be reused. The checkpoint digest covers only
    /// serialized weight bytes; it does not authenticate the manifest or file provenance.
    /// The caller vouches for the file, provenance, and saved session state before using
    /// this method.
    #[cfg(feature = "checkpoint")]
    pub fn load_checkpoint_trusted(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: crate::snapshot::Checkpoint,
    ) -> Result<Self, crate::error::SnapshotError> {
        Self::load_checkpoint_impl(
            config,
            device,
            checkpoint,
            crate::snapshot::SnapshotLimits::default(),
            true,
        )
    }

    #[cfg(feature = "checkpoint")]
    fn load_checkpoint_impl(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: crate::snapshot::Checkpoint,
        limits: crate::snapshot::SnapshotLimits,
        restore_revision: bool,
    ) -> Result<Self, crate::error::SnapshotError> {
        let dto = crate::dynamics::snapshot::parse_inference_manifest(
            checkpoint.manifest_json(),
            checkpoint.weights(),
            limits,
        )?;
        let mut model = Self::build(config, device)?;
        if crate::dynamics::snapshot::config_v1(config) != dto.architecture.resolved_config
            || crate::dynamics::snapshot::semantic_identity(&crate::dynamics::snapshot::config_v1(
                config,
            )) != dto.architecture.semantic_identity
            || dto.observation.dim != config.obs_dim()
            || dto.action.dim != config.action_dim()
        {
            return Err(crate::error::SnapshotError::ConfigMismatch);
        }
        let revision = u128::from_str_radix(&dto.model_revision, 16).map_err(|_| {
            crate::error::SnapshotError::Manifest {
                reason: "invalid model revision".into(),
            }
        })?;
        let applied =
            crate::internal::record::load_weights(&mut model.inner, checkpoint.into_weights())
                .map_err(crate::error::SnapshotError::Store)?;
        if !applied {
            return Err(crate::error::SnapshotError::Weights {
                reason: "weight names or shapes do not match the model",
            });
        }
        if restore_revision {
            model.revision = WeightRevision(revision);
        }
        Ok(model)
    }
    /// Allocate an initial carry for `batch` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] when the state tensor size is not addressable.
    pub fn initial_carry(&self, batch: NonZeroUsize) -> Result<Carry, ModelError> {
        self.initial_carry_with_limit(batch, isize::MAX as usize)
    }

    /// Allocate an initial carry only when its state tensor fits the caller's byte budget.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] when `max_state_bytes` is zero or the state tensor
    /// size is not addressable, and [`ModelError::Limit`] when the state needs more than
    /// `max_state_bytes`; nothing is allocated then.
    pub fn initial_carry_with_limit(
        &self,
        batch: NonZeroUsize,
        max_state_bytes: usize,
    ) -> Result<Carry, ModelError> {
        if max_state_bytes == 0 {
            return Err(ModelError::InvalidInput(
                "carry state limit must be nonzero",
            ));
        }
        let batch = batch.get();
        let state_bytes = batch
            .checked_mul(self.shape.hidden)
            .and_then(|elements| elements.checked_mul(size_of::<f32>()))
            .filter(|bytes| *bytes <= isize::MAX.cast_unsigned())
            .ok_or(ModelError::InvalidInput("carry state size overflow"))?;
        if state_bytes > max_state_bytes {
            return Err(ModelError::Limit {
                what: "carry state bytes",
            });
        }
        let device = self.device();
        Ok(Carry::new(
            Tensor::zeros(
                [batch, self.shape.hidden],
                (&device, burn::tensor::DType::F32),
            ),
            self.revision,
            self.shape.config_identity.clone(),
            self.shape.config_digest,
            device.clone(),
            device.is_autodiff(),
            0,
        ))
    }
    /// Encode and assimilate `[B, obs_dim]` observations into a sampled posterior.
    ///
    /// `carry` must belong to this model revision, configuration, and device. `observations` must
    /// be an f32 tensor on the model's device and autodiff mode with shape `[B, obs_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::StaleCarry`], [`ModelError::SemanticIdentityMismatch`],
    /// [`ModelError::ConfigMismatch`], or [`ModelError::DeviceMismatch`] for an incompatible
    /// carry, and [`ModelError::Shape`], [`ModelError::InvalidInput`], or
    /// [`ModelError::DeviceMismatch`] for an incompatible observation tensor.
    pub fn observe(
        &self,
        carry: &Carry,
        observations: Tensor<2>,
        noise: Noise,
    ) -> Result<Posterior, ModelError> {
        self.check_carry(carry)?;
        let batch = carry.h.dims()[0];
        self.check_input("observations", &observations, &[batch, self.shape.obs])?;
        let features = self.encode(observations)?;
        self.observe_features(carry, features, noise)
    }

    /// Assimilate an observation with a probability-weighted posterior latent.
    /// This path is deterministic and does not draw from the device or keyed RNG.
    pub fn observe_mean_field(
        &self,
        carry: &Carry,
        observations: Tensor<2>,
    ) -> Result<Posterior, ModelError> {
        self.check_carry(carry)?;
        let batch = carry.h.dims()[0];
        self.check_input("observations", &observations, &[batch, self.shape.obs])?;
        let features = self.encode(observations)?;
        self.observe_features_mean_field(carry, features)
    }

    /// Encode observations with the built-in encoder: `[B, obs_dim] -> [B, feature_dim]`.
    pub fn encode(&self, observations: Tensor<2>) -> Result<Tensor<2>, ModelError> {
        self.check_input(
            "observations",
            &observations,
            &[observations.dims()[0], self.shape.obs],
        )?;
        Ok(self.inner.encoder.forward(observations))
    }

    /// Assimilate caller-produced features with the model posterior.
    pub fn observe_features(
        &self,
        carry: &Carry,
        features: Tensor<2>,
        noise: Noise,
    ) -> Result<Posterior, ModelError> {
        self.check_carry(carry)?;
        let batch = carry.h.dims()[0];
        let expected_feature = self.shape.resolved.feature_dim();
        self.check_input("features", &features, &[batch, expected_feature])?;
        let device = self.device();
        let logits = self
            .inner
            .posterior
            .forward(Tensor::cat(vec![carry.h.clone(), features], 1))
            .reshape([batch, self.shape.groups, self.shape.classes]);
        let probs = crate::distributions::soft_latent_unimix(logits, self.shape.unimix).reshape([
            batch,
            self.shape.groups,
            self.shape.classes,
        ]);
        let draws = super::noise::inference_uniforms(
            noise,
            batch * self.shape.groups,
            carry.step,
            0,
            super::noise::NoisePurpose::Observe,
            &device,
        );
        let z = crate::distributions::sample_categorical(probs, draws)
            .reshape([batch, self.shape.groups * self.shape.classes]);
        Ok(Posterior::new(
            carry.h.clone(),
            z,
            self.revision,
            self.shape.config_identity.clone(),
            self.shape.config_digest,
            device.clone(),
            device.is_autodiff(),
            carry.step,
        ))
    }

    /// Assimilate caller-produced features with the unimixed posterior
    /// probabilities as the latent value, without sampling.
    pub fn observe_features_mean_field(
        &self,
        carry: &Carry,
        features: Tensor<2>,
    ) -> Result<Posterior, ModelError> {
        self.check_carry(carry)?;
        let batch = carry.h.dims()[0];
        self.check_input(
            "features",
            &features,
            &[batch, self.shape.resolved.feature_dim()],
        )?;
        let device = self.device();
        let logits = self
            .inner
            .posterior
            .forward(Tensor::cat(vec![carry.h.clone(), features], 1))
            .reshape([batch, self.shape.groups, self.shape.classes]);
        let z = crate::distributions::soft_latent_unimix(logits, self.shape.unimix);
        Ok(Posterior::new(
            carry.h.clone(),
            z,
            self.revision,
            self.shape.config_identity.clone(),
            self.shape.config_digest,
            device.clone(),
            device.is_autodiff(),
            carry.step,
        ))
    }
    /// Apply actions `[B, action_dim]` to a posterior and advance its recurrent state by one step.
    ///
    /// The posterior and actions must match this model's revision, configuration, device, and
    /// autodiff mode. A zero-width action dimension is valid for action-free models.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::StaleCarry`], [`ModelError::SemanticIdentityMismatch`],
    /// [`ModelError::ConfigMismatch`], or [`ModelError::DeviceMismatch`] for an incompatible
    /// posterior; [`ModelError::Shape`], [`ModelError::InvalidInput`], or
    /// [`ModelError::DeviceMismatch`] for an invalid action tensor; or [`ModelError::Limit`] when
    /// the step counter is exhausted.
    pub fn advance(&self, posterior: &Posterior, actions: Tensor<2>) -> Result<Carry, ModelError> {
        self.check_posterior(posterior)?;
        self.check_input(
            "actions",
            &actions,
            &[posterior.batch_size(), self.shape.actions],
        )?;
        let step = posterior.step.checked_add(1).ok_or(ModelError::Limit {
            what: "state step counter",
        })?;
        let device = self.device();
        let h = self.inner.gru.step(
            super::core::append_action(posterior.z.clone(), actions),
            posterior.h.clone(),
        );
        Ok(Carry::new(
            h,
            self.revision,
            self.shape.config_identity.clone(),
            self.shape.config_digest,
            device.clone(),
            device.is_autodiff(),
            step,
        ))
    }
    /// Decode a posterior to `[B, obs_dim]` without advancing its state.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::StaleCarry`], [`ModelError::SemanticIdentityMismatch`],
    /// [`ModelError::ConfigMismatch`], or [`ModelError::DeviceMismatch`] when `posterior` does not
    /// belong to this model's revision, configuration, and device.
    pub fn reconstruct(&self, posterior: &Posterior) -> Result<Tensor<2>, ModelError> {
        self.check_posterior(posterior)?;
        let [batch, _] = posterior.h.dims();
        Ok(self
            .inner
            .decoder
            .forward(Tensor::cat(
                vec![posterior.h.clone(), posterior.z.clone()],
                1,
            ))
            .reshape([batch, self.shape.obs]))
    }
    /// [`Self::forecast_mean_field_with_limits`] under [`ForecastLimits::addressable`].
    ///
    /// [`ForecastLimits::addressable`]: super::forecast::ForecastLimits::addressable
    pub fn forecast_mean_field(
        &self,
        posterior: &Posterior,
        actions: Tensor<3>,
    ) -> Result<super::forecast::Forecast, ModelError> {
        self.forecast_mean_field_with_limits(posterior, actions, ForecastLimits::addressable())
    }

    /// Forecast probability-weighted future latents within explicit resource limits.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::StaleCarry`], [`ModelError::SemanticIdentityMismatch`],
    /// [`ModelError::ConfigMismatch`], or [`ModelError::DeviceMismatch`] for an incompatible
    /// posterior; [`ModelError::Shape`], [`ModelError::InvalidInput`], or
    /// [`ModelError::DeviceMismatch`] unless `actions` is f32 on the model's device and autodiff
    /// mode with shape `[B, horizon, action_dim]` and nonzero horizon; [`ModelError::Limit`] when
    /// a caller limit is exceeded or the posterior step counter would overflow; or
    /// [`ModelError::InvalidInput`] when a forecast size overflows or exceeds addressable memory.
    pub fn forecast_mean_field_with_limits(
        &self,
        posterior: &Posterior,
        actions: Tensor<3>,
        limits: ForecastLimits,
    ) -> Result<super::forecast::Forecast, ModelError> {
        self.check_posterior(posterior)?;
        super::forecast::forecast_mean_field(self, posterior, actions, limits)
    }
    /// [`Self::forecast_sampled_with_limits`] under [`ForecastLimits::addressable`].
    ///
    /// [`ForecastLimits::addressable`]: super::forecast::ForecastLimits::addressable
    pub fn forecast_sampled(
        &self,
        posterior: &Posterior,
        actions: Tensor<3>,
        particles: NonZeroUsize,
        noise: Noise,
    ) -> Result<super::forecast::SampledForecast, ModelError> {
        self.forecast_sampled_with_limits(
            posterior,
            actions,
            particles,
            noise,
            ForecastLimits::addressable(),
        )
    }

    /// Forecast sampled future latents using explicit step, particle, and output-byte limits.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::StaleCarry`], [`ModelError::SemanticIdentityMismatch`],
    /// [`ModelError::ConfigMismatch`], or [`ModelError::DeviceMismatch`] for an incompatible
    /// posterior; [`ModelError::Shape`], [`ModelError::InvalidInput`], or
    /// [`ModelError::DeviceMismatch`] unless `actions` is f32 on the model's device and autodiff
    /// mode with shape `[B, horizon, action_dim]` and nonzero horizon; [`ModelError::Limit`] when
    /// a particle, step, or output-byte limit is exceeded or the posterior step counter would
    /// overflow; or [`ModelError::InvalidInput`] when forecast sizes or random-lane counts overflow
    /// or forecast outputs exceed addressable memory.
    pub fn forecast_sampled_with_limits(
        &self,
        posterior: &Posterior,
        actions: Tensor<3>,
        particles: NonZeroUsize,
        noise: Noise,
        limits: ForecastLimits,
    ) -> Result<super::forecast::SampledForecast, ModelError> {
        self.check_posterior(posterior)?;
        super::forecast::forecast_sampled(self, posterior, actions, particles, noise, limits)
    }

    /// Predict outputs for `[h_t, z_t, a_t]` without advancing state or drawing randomness.
    /// `reward` is `[B, reward_head_width]`; `continuation_logit` is `[B, 1]`.
    pub fn transition_outputs(
        &self,
        posterior: &Posterior,
        action: Tensor<2>,
    ) -> Result<TransitionOutputs, ModelError> {
        self.check_posterior(posterior)?;
        self.check_input(
            "actions",
            &action,
            &[posterior.batch_size(), self.shape.actions],
        )?;
        let state = Tensor::cat(vec![posterior.h.clone(), posterior.z.clone()], 1);
        let (reward, continuation_logit) = self.inner.reward_continue(state, action);
        Ok(TransitionOutputs {
            reward,
            continuation_logit,
        })
    }
    /// Compute unweighted reconstruction and KL losses for a validated sequence batch.
    ///
    /// The batch mask weights losses; masked steps still draw latents and advance the recurrence.
    /// The batch must have observation and action widths matching this model. `objective` supplies
    /// the KL shaping coefficients; each returned term is divided by the number of valid mask
    /// entries, floored at one, so an all-zero mask is permitted and produces zero weighted losses.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the batch widths do not match this model.
    pub fn losses(
        &self,
        batch: &ValidatedBatch,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        self.check_batch_dimensions(batch)?;
        let observations = self.upload_observations(batch, &self.device());
        let features = self.encode_sequence_values(&observations)?;
        self.sequence_losses(batch, observations, features, objective, noise)
    }

    /// Compute losses with attached caller features `[B, T, feature_dim]`; reconstruction targets
    /// remain the observations stored in `batch`.
    ///
    /// The legacy mask is a loss weight, not padding: every row, masked or not, feeds the posterior
    /// and advances the recurrence, and the mask only weights its losses. Every feature row must
    /// therefore be finite, masked rows included. Features are not checked for finiteness, and a
    /// non-finite masked row can make the losses non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the batch widths or feature dimensions do not match, or
    /// [`ModelError::InvalidInput`] or [`ModelError::DeviceMismatch`] when the feature tensor has
    /// an invalid dimension, dtype, device, or autodiff mode.
    pub fn losses_with_features(
        &self,
        batch: &ValidatedBatch,
        features: Tensor<3>,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        let n = batch.batch_size();
        let t = batch.steps();
        self.check_batch_dimensions(batch)?;
        let expected_feature = self.shape.resolved.feature_dim();
        self.check_input("features", &features, &[n, t, expected_feature])?;
        let observations = self.upload_observations(batch, &self.device());
        self.sequence_losses(batch, observations, features, objective, noise)
    }

    /// The legacy-batch objective behind [`Model::losses`] and [`Model::losses_with_features`]
    /// over `observations`, `batch`'s observations already uploaded, which this reuses as the
    /// reconstruction targets rather than uploading them again. The callers have checked the
    /// batch dimensions and `features`.
    fn sequence_losses(
        &self,
        batch: &ValidatedBatch,
        observations: Tensor<3>,
        features: Tensor<3>,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        use super::noise::UniformSource as _;
        let n = batch.batch_size();
        let t = batch.steps();
        let device = self.device();
        let actions = Tensor::from_data(
            TensorData::new(batch.actions().to_vec(), [n, t, self.shape.actions]),
            &device,
        );
        let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
        // The validated mask is binary, so this count is exact; it equals the device sum the
        // two-pass route read back for up to 2^24 valid rows, where both are exact.
        let valid = (batch.mask().iter().filter(|value| **value == 1.0).count() as f32).max(1.0);
        // Compat keeps Oniro's Rand conversion; Keyed uses the crate's 23-bit transform.
        let mut source = super::noise::sequence_rng(noise);
        let config = self.shape.resolved.legacy(objective);
        let (reconstruction, kl) = super::core::sequence_reconstruction_kl(
            self.inner(),
            &config,
            StepInputs {
                observations: &observations,
                actions: &actions,
                mask: &mask,
                features: &features,
            },
            valid,
            || source.uniform_f32(),
            &device,
        )?;
        Ok(DynamicsLosses { reconstruction, kl })
    }

    /// Compute the v1 reconstruction+KL objective over successor-aligned data.
    /// Sparse successor, reward, and continuation labels remain unused by this
    /// named objective; valid prefixes and reset boundaries control recurrence. Loss terms are
    /// averaged over valid rows.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] for observation or action widths that differ from the model,
    /// or [`ModelError::InvalidInput`] when the action schema differs or the batch has no valid
    /// row.
    pub fn losses_transitions(
        &self,
        batch: &ValidatedTransitionBatch,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        self.losses_prepared(&self.prepare_transitions(batch)?, objective, noise)
    }

    /// [`Model::losses_transitions`] over a batch already uploaded by
    /// [`Model::prepare_transitions`]: the same values, without the host-to-device copies.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`], [`ModelError::InvalidInput`], or
    /// [`ModelError::DeviceMismatch`] if the prepared tensors or action schema do not match this
    /// model.
    pub fn losses_prepared(
        &self,
        batch: &PreparedTransitions,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        self.check_prepared(batch)?;
        let features = self.encode_sequence_values(&batch.observations)?;
        self.prepared_losses_with_features(batch, features, objective, noise)
    }

    /// Compute reconstruction+KL with caller-produced attached features
    /// `[B,T,feature_dim]`. Encoder parameters remain in the caller's graph.
    ///
    /// # Errors
    ///
    /// Returns the batch compatibility errors of [`Self::losses_transitions`], or
    /// [`ModelError::Shape`], [`ModelError::InvalidInput`], or [`ModelError::DeviceMismatch`] if
    /// `features` do not have the expected shape, dtype, device, or autodiff mode.
    pub fn losses_transitions_with_features(
        &self,
        batch: &ValidatedTransitionBatch,
        features: Tensor<3>,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        let batch = self.prepare_transitions(batch)?;
        self.prepared_losses_with_features(&batch, features, objective, noise)
    }

    /// Upload a validated transition batch to this model's device once; see
    /// [`PreparedTransitions`].
    ///
    /// # Errors
    ///
    /// The checks of [`Model::losses_transitions`]: observation and action widths and the action
    /// schema must match this model and the batch must hold a valid row.
    pub fn prepare_transitions(
        &self,
        batch: &ValidatedTransitionBatch,
    ) -> Result<PreparedTransitions, ModelError> {
        let shape = batch.shape();
        self.check_transition_batch(batch, shape.obs_dim(), shape.action_dim())?;
        let n = shape.batch_size();
        let t = shape.steps();
        let device = self.device();
        let observations = zero_invalid_rows(batch.observations(), batch.valid(), self.shape.obs);
        let observations = Tensor::from_data(
            TensorData::new(observations, [n, t, self.shape.obs]),
            &device,
        );
        let actions = zero_invalid_rows(batch.actions(), batch.valid(), self.shape.actions);
        let actions = Tensor::from_data(
            TensorData::new(actions, [n, t, self.shape.actions]),
            &device,
        );
        let mask = batch
            .valid()
            .iter()
            .map(|valid| if *valid { 1.0 } else { 0.0 })
            .collect::<Vec<f32>>();
        let reset = (0..n)
            .flat_map(|b| {
                (0..t).map(move |step| {
                    let index = b * t + step;
                    if batch.valid()[index]
                        && batch
                            .metadata()
                            .reset_before_current()
                            .is_some_and(|rows| rows[index])
                    {
                        1.0
                    } else {
                        0.0
                    }
                })
            })
            .collect::<Vec<f32>>();
        let mask = Tensor::from_data(TensorData::new(mask, [n, t]), &device);
        let reset = Tensor::from_data(TensorData::new(reset, [n, t]), &device);
        Ok(PreparedTransitions {
            observations,
            actions,
            mask,
            reset,
            valid_rows: batch.valid_rows(),
            action_schema: batch.action_schema().semantic_identity_material(),
        })
    }

    fn check_prepared(&self, batch: &PreparedTransitions) -> Result<(), ModelError> {
        let [n, t] = batch.mask.dims();
        self.check_input("observations", &batch.observations, &[n, t, self.shape.obs])?;
        self.check_input("actions", &batch.actions, &[n, t, self.shape.actions])?;
        if batch.action_schema
            != self
                .shape
                .resolved
                .action_schema()
                .semantic_identity_material()
        {
            return Err(ModelError::InvalidInput(
                "action schema does not match model identity",
            ));
        }
        Ok(())
    }

    fn prepared_losses_with_features(
        &self,
        batch: &PreparedTransitions,
        features: Tensor<3>,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        self.check_prepared(batch)?;
        let [n, t] = batch.mask.dims();
        self.check_input(
            "features",
            &features,
            &[n, t, self.shape.resolved.feature_dim()],
        )?;
        let device = self.device();
        let mask = batch.mask.clone();
        let features = features.mask_fill(
            mask.clone().equal_elem(0.0).reshape([n, t, 1]).expand([
                n,
                t,
                self.shape.resolved.feature_dim(),
            ]),
            0.0,
        );
        let config = self.shape.resolved.legacy(objective);
        let (reconstruction, kl) = super::core::reconstruction_kl(
            self.inner(),
            &config,
            StepInputs {
                observations: &batch.observations,
                actions: &batch.actions,
                mask: &mask,
                features: &features,
            },
            &batch.reset,
            noise,
            batch.valid_rows,
            &device,
        )?;
        Ok(DynamicsLosses { reconstruction, kl })
    }

    fn check_transition_batch(
        &self,
        batch: &ValidatedTransitionBatch,
        obs_dim: usize,
        action_dim: usize,
    ) -> Result<(), ModelError> {
        if obs_dim != self.shape.obs {
            return Err(ModelError::Shape {
                field: "observations",
                expected: vec![self.shape.obs],
                actual: vec![obs_dim],
            });
        }
        if action_dim != self.shape.actions {
            return Err(ModelError::Shape {
                field: "actions",
                expected: vec![self.shape.actions],
                actual: vec![action_dim],
            });
        }
        if batch.action_schema().semantic_identity_material()
            != self
                .shape
                .resolved
                .action_schema()
                .semantic_identity_material()
        {
            return Err(ModelError::InvalidInput(
                "action schema does not match model identity",
            ));
        }
        if !batch.valid().iter().any(|valid| *valid) {
            return Err(ModelError::InvalidInput(
                "transition batch contains no valid rows",
            ));
        }
        Ok(())
    }

    /// Encode `[B, T, obs_dim]` in one encoder pass over its `B * T` rows: `[B, T, feature_dim]`.
    fn encode_sequence_values(&self, observations: &Tensor<3>) -> Result<Tensor<3>, ModelError> {
        let [n, t, _] = observations.dims();
        self.check_input("observations", observations, &[n, t, self.shape.obs])?;
        Ok(super::core::encode_steps(
            self.inner(),
            observations.clone(),
        ))
    }
    /// Upload `batch`'s `[B, T, obs_dim]` observations to `device` once.
    fn upload_observations(&self, batch: &ValidatedBatch, device: &Device) -> Tensor<3> {
        Tensor::from_data(
            TensorData::new(
                batch.observations().to_vec(),
                [batch.batch_size(), batch.steps(), self.shape.obs],
            ),
            device,
        )
    }
    fn check_batch_dimensions(&self, batch: &ValidatedBatch) -> Result<(), ModelError> {
        if batch.obs_dim() != self.shape.obs {
            return Err(ModelError::Shape {
                field: "observations",
                expected: vec![self.shape.obs],
                actual: vec![batch.obs_dim()],
            });
        }
        if batch.action_dim() != self.shape.actions {
            return Err(ModelError::Shape {
                field: "actions",
                expected: vec![self.shape.actions],
                actual: vec![batch.action_dim()],
            });
        }
        Ok(())
    }
    pub(super) fn check_input<const D: usize>(
        &self,
        field: &'static str,
        input: &Tensor<D>,
        expected: &[usize],
    ) -> Result<(), ModelError> {
        self.check_input_context(input)?;
        let actual = input.dims();
        let empty_action_width = field.ends_with("actions")
            && expected.last() == Some(&0)
            && actual.as_slice() == expected;
        if actual.contains(&0) && !empty_action_width {
            return Err(ModelError::InvalidInput(
                "tensor dimensions must be nonzero",
            ));
        }
        if actual.as_slice() != expected {
            return Err(ModelError::Shape {
                field,
                expected: expected.to_vec(),
                actual: actual.to_vec(),
            });
        }
        Ok(())
    }
    fn check_input_context<const D: usize>(&self, input: &Tensor<D>) -> Result<(), ModelError> {
        if input.dtype() != burn::tensor::DType::F32 {
            return Err(ModelError::InvalidInput(
                "model inputs must use f32 tensors",
            ));
        }
        let device = self.device();
        if input.device() != device || input.is_autodiff() != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    fn check_carry(&self, carry: &Carry) -> Result<(), ModelError> {
        if carry.revision != self.revision {
            return Err(ModelError::StaleCarry);
        }
        if carry.semantic_identity != self.shape.config_identity {
            return Err(ModelError::SemanticIdentityMismatch);
        }
        if carry.config_digest != self.shape.config_digest {
            return Err(ModelError::ConfigMismatch {
                expected: self.shape.config_digest,
                actual: carry.config_digest,
            });
        }
        let device = self.device();
        if carry.device != device || carry.autodiff != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    fn check_posterior(&self, posterior: &Posterior) -> Result<(), ModelError> {
        if posterior.revision != self.revision {
            return Err(ModelError::StaleCarry);
        }
        if posterior.semantic_identity != self.shape.config_identity {
            return Err(ModelError::SemanticIdentityMismatch);
        }
        if posterior.config_digest != self.shape.config_digest {
            return Err(ModelError::ConfigMismatch {
                expected: self.shape.config_digest,
                actual: posterior.config_digest,
            });
        }
        let device = self.device();
        if posterior.device != device || posterior.autodiff != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    pub(crate) fn inner(&self) -> &Dynamics {
        &self.inner
    }
    /// The device of the model's parameters, read from one encoder weight (see
    /// `LatentEncoder::device`).
    pub(crate) fn device(&self) -> Device {
        self.inner.encoder.device()
    }
    pub(super) fn shape(&self) -> &ModelShape {
        &self.shape
    }
}

impl ResolvedConfig {
    /// Build a model with the backend's seeded compatibility initializers.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Invalid`](crate::error::ConfigError::Invalid) when `device` is not
    /// configured for `f32` floats, the only precision dynamics model v1 supports.
    pub fn build_model(&self, device: &Device) -> Result<Model, crate::error::ConfigError> {
        Model::build(self, device)
    }

    /// Build a model with the selected initializer.
    ///
    /// # Errors
    ///
    /// As [`Self::build_model`].
    pub fn build_model_with_init(
        &self,
        device: &Device,
        init: Init,
    ) -> Result<Model, crate::error::ConfigError> {
        let Init::Keyed(key) = init else {
            return self.build_model(device);
        };
        check_f32_device(device)?;
        let raw = self.model_config();
        let inner =
            Dynamics::new_keyed(&raw, device, key, super::noise::StreamId::new(0x494e_4954))?;
        Ok(Model::from_resolved(inner, self, &raw))
    }
}

fn check_f32_device(device: &Device) -> Result<(), crate::error::ConfigError> {
    let dtype: burn::tensor::DType = device.settings().float_dtype.into();
    if dtype != burn::tensor::DType::F32 {
        return Err(crate::error::ConfigError::Invalid {
            field: "device float dtype",
            reason: "must be f32",
        });
    }
    Ok(())
}

fn zero_invalid_rows(values: &[f32], valid: &[bool], width: usize) -> Vec<f32> {
    if width == 0 {
        return Vec::new();
    }
    let mut output = Vec::with_capacity(values.len());
    for (row, is_valid) in values.chunks_exact(width).zip(valid) {
        if *is_valid {
            output.extend_from_slice(row);
        } else {
            output.resize(output.len() + width, 0.0);
        }
    }
    output
}

#[cfg(all(test, feature = "flex"))]
mod tests {

    #[test]
    fn step_counter_exhaustion_is_a_limit() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 13);
        let noise = keyed_noise(13);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let mut posterior = model
            .observe(&carry, Tensor::zeros([1, config.obs_dim()], &device), noise)
            .unwrap();
        posterior.step = u64::MAX - 1;
        let one_step = || Tensor::zeros([1, 1, config.action_dim()], &device);
        assert!(
            model
                .forecast_sampled(&posterior, one_step(), NonZeroUsize::new(1).unwrap(), noise)
                .is_ok(),
            "a forecast whose last step is u64::MAX stays within the counter"
        );
        let mut exhausted = posterior.clone();
        exhausted.step = u64::MAX;
        assert!(
            matches!(
                model.forecast_sampled(
                    &exhausted,
                    one_step(),
                    NonZeroUsize::new(1).unwrap(),
                    noise
                ),
                Err(ModelError::Limit { .. })
            ),
            "a forecast from u64::MAX must be ModelError::Limit"
        );
        let actions = || Tensor::zeros([1, 2, config.action_dim()], &device);
        assert!(
            matches!(
                model.forecast_sampled(&posterior, actions(), NonZeroUsize::new(1).unwrap(), noise),
                Err(ModelError::Limit { .. })
            ),
            "forecast counter exhaustion must be ModelError::Limit"
        );
        assert!(matches!(
            model.forecast_mean_field(&posterior, actions()),
            Err(ModelError::Limit { .. })
        ));
        let last = model
            .advance(&posterior, Tensor::zeros([1, config.action_dim()], &device))
            .unwrap();
        let posterior = model
            .observe(&last, Tensor::zeros([1, config.obs_dim()], &device), noise)
            .unwrap();
        assert!(matches!(
            model.advance(&posterior, Tensor::zeros([1, config.action_dim()], &device)),
            Err(ModelError::Limit { .. })
        ));
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn checkpoint_save_rejects_nonfinite_model_weights() {
        use burn::module::{Module, ModuleMapper, Param};
        struct Poison;
        impl ModuleMapper for Poison {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                param.map(|tensor| tensor.mul_scalar(f32::NAN))
            }
        }
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &Device::flex(), 0x53).map(&mut Poison);
        assert!(
            matches!(
                model.save_checkpoint(),
                Err(crate::error::SnapshotError::Weights { .. })
            ),
            "checkpoint save accepted non-finite weights"
        );
    }
    use super::*;
    use crate::data::BatchShape;
    use crate::dynamics::config::ConfigInput;

    fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("tensor data contains f32 values")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// A model with keyed initialization, which leaves Flex's global RNG alone.
    fn keyed_model(config: &ResolvedConfig, device: &Device, key: u64) -> Model {
        config
            .build_model_with_init(device, Init::Keyed(super::super::noise::NoiseKey::new(key)))
            .expect("a resolved configuration should build a keyed model")
    }

    /// Keyed noise for a test that needs no compatibility draws.
    fn keyed_noise(key: u64) -> Noise {
        Noise::Keyed {
            key: super::super::noise::NoiseKey::new(key),
            stream: super::super::noise::StreamId::new(0),
        }
    }

    #[test]
    fn revision_counter_reports_exhaustion_without_wrapping() {
        let counter = AtomicU64::new(u64::MAX);
        assert_eq!(checked_next_counter(&counter), None);
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn observe_and_losses_delegate_to_feature_seams_bit_exactly() {
        use crate::data::{TransitionBatchInput, ValidatedBatch};
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0x53);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let obs = Tensor::from_data(TensorData::new(vec![0.1, -0.2, 0.3, 0.4], [1, 4]), &device);
        let encoded = model.encode(obs.clone()).unwrap();
        let a = model
            .observe(
                &carry,
                obs,
                Noise::Keyed {
                    key: super::super::noise::NoiseKey::new(55),
                    stream: super::super::noise::StreamId::new(3),
                },
            )
            .unwrap();
        let b = model
            .observe_features(
                &carry,
                encoded,
                Noise::Keyed {
                    key: super::super::noise::NoiseKey::new(55),
                    stream: super::super::noise::StreamId::new(3),
                },
            )
            .unwrap();
        assert_eq!(bits(a.z), bits(b.z));

        let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(1, 2, 4, 2),
            vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0; 2],
            vec![1.0; 2],
            vec![1.0; 2],
        ))
        .unwrap();
        let features = model
            .encode_sequence_values(&model.upload_observations(&batch, &device))
            .unwrap();
        let key_noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(56),
            stream: super::super::noise::StreamId::new(4),
        };
        let built_in = model
            .losses(&batch, &Objective::default(), key_noise)
            .unwrap();
        let custom = model
            .losses_with_features(&batch, features, &Objective::default(), key_noise)
            .unwrap();
        assert_eq!(bits(built_in.reconstruction), bits(custom.reconstruction));
        assert_eq!(bits(built_in.kl), bits(custom.kl));
    }

    #[test]
    fn feature_seams_return_typed_shape_and_device_errors() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0x5e);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let wrong_width = Tensor::zeros([1, config.feature_dim() - 1], &device);
        assert!(matches!(
            model.observe_features(&carry, wrong_width, Noise::Compat),
            Err(ModelError::Shape {
                field: "features",
                ..
            })
        ));
        #[cfg(feature = "training")]
        {
            let other_device = Device::flex().autodiff();
            let wrong_device = Tensor::zeros([1, config.feature_dim()], &other_device);
            assert!(matches!(
                model.observe_features(&carry, wrong_device, Noise::Compat),
                Err(ModelError::DeviceMismatch)
            ));
        }
    }

    #[test]
    fn public_tensor_inputs_validate_width_device_autodiff_and_loss_batch() {
        use crate::data::{TransitionBatchInput, ValidatedBatch};
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0x1a);
        assert!(matches!(
            model.encode(Tensor::zeros([1, config.obs_dim() - 1], &device)),
            Err(ModelError::Shape {
                field: "observations",
                ..
            })
        ));
        #[cfg(feature = "training")]
        {
            let autodiff_input = Tensor::zeros([1, config.obs_dim()], &device.clone().autodiff());
            assert!(matches!(
                model.encode(autodiff_input),
                Err(ModelError::DeviceMismatch)
            ));
        }

        let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(1, 1, config.obs_dim(), config.action_dim()),
            vec![0.0; config.obs_dim()],
            vec![0.0; config.action_dim()],
            vec![0.0],
            vec![1.0],
            vec![1.0],
        ))
        .unwrap();
        let wrong_batch_features = Tensor::zeros([2, 1, config.feature_dim()], &device);
        assert!(matches!(
            model.losses_with_features(
                &batch,
                wrong_batch_features,
                &Objective::default(),
                Noise::Compat,
            ),
            Err(ModelError::Shape {
                field: "features",
                expected,
                actual,
            }) if expected == vec![1, 1, config.feature_dim()]
                && actual == vec![2, 1, config.feature_dim()]
        ));
    }

    #[test]
    fn losses_and_attached_features_match_for_padded_multi_lane_batches() {
        use crate::data::{TransitionBatchInput, ValidatedBatch};

        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 431);
        let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(3, 4, 4, 2),
            (0..48).map(|i| i as f32 / 20.0).collect(),
            (0..24).map(|i| (i % 2) as f32).collect(),
            (0..12).map(|i| i as f32 / 10.0).collect(),
            vec![1.0; 12],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ))
        .unwrap();
        let features = model
            .encode_sequence_values(&model.upload_observations(&batch, &device))
            .unwrap();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(431),
            stream: super::super::noise::StreamId::new(17),
        };
        let direct = model.losses(&batch, &Objective::default(), noise).unwrap();
        let attached = model
            .losses_with_features(&batch, features, &Objective::default(), noise)
            .unwrap();
        assert_eq!(bits(direct.reconstruction), bits(attached.reconstruction));
        assert_eq!(bits(direct.kl), bits(attached.kl));
    }

    #[test]
    fn attached_loss_features_report_shape_and_context_errors() {
        use crate::data::{TransitionBatchInput, ValidatedBatch};

        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0xa7);
        let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(2, 3, config.obs_dim(), config.action_dim()),
            vec![0.0; 2 * 3 * config.obs_dim()],
            vec![0.0; 2 * 3 * config.action_dim()],
            vec![0.0; 6],
            vec![1.0; 6],
            vec![1.0; 6],
        ))
        .unwrap();
        let objective = Objective::default();
        let noise = Noise::Compat;
        let expected = vec![2, 3, config.feature_dim()];

        for (features, actual) in [
            (
                Tensor::zeros([1, 3, config.feature_dim()], &device),
                vec![1, 3, config.feature_dim()],
            ),
            (
                Tensor::zeros([2, 2, config.feature_dim()], &device),
                vec![2, 2, config.feature_dim()],
            ),
            (
                Tensor::zeros([2, 3, config.feature_dim() - 1], &device),
                vec![2, 3, config.feature_dim() - 1],
            ),
        ] {
            assert!(matches!(
                model.losses_with_features(&batch, features, &objective, noise),
                Err(ModelError::Shape { field: "features", expected: e, actual: a })
                    if e == expected && a == actual
            ));
        }

        #[cfg(feature = "training")]
        {
            let wrong_context =
                Tensor::zeros([2, 3, config.feature_dim()], &device.clone().autodiff());
            assert!(matches!(
                model.losses_with_features(&batch, wrong_context, &objective, noise),
                Err(ModelError::DeviceMismatch)
            ));
        }

        let bad_obs_batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(2, 3, config.obs_dim() - 1, config.action_dim()),
            vec![0.0; 2 * 3 * (config.obs_dim() - 1)],
            vec![0.0; 2 * 3 * config.action_dim()],
            vec![0.0; 6],
            vec![1.0; 6],
            vec![1.0; 6],
        ))
        .unwrap();
        assert!(matches!(
            model.losses(&bad_obs_batch, &objective, noise),
            Err(ModelError::Shape { field: "observations", expected, actual })
                if expected == vec![config.obs_dim()] && actual == vec![config.obs_dim() - 1]
        ));
        assert!(matches!(
            model.losses_with_features(&bad_obs_batch, Tensor::zeros([2, 3, config.feature_dim()], &device), &objective, noise),
            Err(ModelError::Shape { field: "observations", expected, actual })
                if expected == vec![config.obs_dim()] && actual == vec![config.obs_dim() - 1]
        ));

        let bad_action_batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(2, 3, config.obs_dim(), config.action_dim() + 1),
            vec![0.0; 2 * 3 * config.obs_dim()],
            vec![0.0; 2 * 3 * (config.action_dim() + 1)],
            vec![0.0; 6],
            vec![1.0; 6],
            vec![1.0; 6],
        ))
        .unwrap();
        assert!(matches!(
            model.losses(&bad_action_batch, &objective, noise),
            Err(ModelError::Shape { field: "actions", expected, actual })
                if expected == vec![config.action_dim()] && actual == vec![config.action_dim() + 1]
        ));
        assert!(matches!(
            model.losses_with_features(
                &bad_action_batch,
                Tensor::zeros([2, 3, config.feature_dim()], &device),
                &objective,
                noise,
            ),
            Err(ModelError::Shape { field: "actions", expected, actual })
                if expected == vec![config.action_dim()] && actual == vec![config.action_dim() + 1]
        ));
    }

    #[test]
    #[cfg(feature = "training")]
    fn every_public_action_and_observation_family_checks_context() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0xc7);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let posterior = model
            .observe(
                &carry,
                Tensor::zeros([1, config.obs_dim()], &device),
                keyed_noise(0xc7),
            )
            .unwrap();
        let other_context = device.autodiff();
        assert!(matches!(
            model.observe(
                &carry,
                Tensor::zeros([1, config.obs_dim()], &other_context),
                Noise::Compat,
            ),
            Err(ModelError::DeviceMismatch)
        ));
        assert!(matches!(
            model.advance(
                &posterior,
                Tensor::zeros([1, config.action_dim()], &other_context),
            ),
            Err(ModelError::DeviceMismatch)
        ));
        assert!(matches!(
            model.transition_outputs(
                &posterior,
                Tensor::zeros([1, config.action_dim()], &other_context),
            ),
            Err(ModelError::DeviceMismatch)
        ));
        assert!(matches!(
            model.forecast_mean_field(
                &posterior,
                Tensor::zeros([1, 1, config.action_dim()], &other_context),
            ),
            Err(ModelError::DeviceMismatch)
        ));
    }

    #[test]
    fn transition_outputs_equal_the_heads_used_by_sequence_losses() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            reward_bins: crate::config::Field::Set(5),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 83);
        let carry = model.initial_carry(NonZeroUsize::new(2).unwrap()).unwrap();
        let posterior = model
            .observe(
                &carry,
                Tensor::from_data(
                    TensorData::new(vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5], [2, 4]),
                    &device,
                ),
                Noise::Keyed {
                    key: super::super::noise::NoiseKey::new(83),
                    stream: super::super::noise::StreamId::new(2),
                },
            )
            .unwrap();
        let action = Tensor::from_data(TensorData::new(vec![1.0, 0.0, 0.0, 1.0], [2, 2]), &device);
        let outputs = model
            .transition_outputs(&posterior, action.clone())
            .unwrap();
        let state = Tensor::cat(vec![posterior.h.clone(), posterior.z.clone()], 1);
        let expected = model.inner.reward_continue(state, action);
        assert_eq!(outputs.reward.dims(), [2, 5]);
        assert_eq!(outputs.continuation_logit.dims(), [2, 1]);
        assert_eq!(bits(outputs.reward), bits(expected.0));
        assert_eq!(bits(outputs.continuation_logit), bits(expected.1));
    }

    #[test]
    fn keyed_initialization_is_path_stable_and_bounded() {
        use burn::module::{Module, ModuleVisitor};
        struct Values {
            tensors: Vec<Vec<f32>>,
            bounds: Vec<f32>,
            last_bound: f32,
        }
        impl ModuleVisitor for Values {
            fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
                let dims = param.val().dims();
                let fan_in = if D == 4 {
                    dims[1..].iter().product::<usize>()
                } else if D == 2 {
                    dims[0]
                } else {
                    0
                };
                if fan_in != 0 {
                    self.last_bound = 1.0 / (fan_in as f32).sqrt();
                }
                self.bounds.push(self.last_bound);
                self.tensors
                    .push(param.val().into_data().try_to_vec::<f32>().unwrap());
            }
        }
        fn values(model: &Model) -> Values {
            let mut values = Values {
                tensors: Vec::new(),
                bounds: Vec::new(),
                last_bound: 1.0,
            };
            model.visit(&mut values);
            values
        }

        // The unrelated draw below advances Flex's global RNG on purpose.
        let _rng = crate::internal::test_rng::FlexRngGuard::lock();
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let key = super::super::noise::NoiseKey::new(101);
        let first = config
            .build_model_with_init(&device, Init::Keyed(key))
            .unwrap();
        let _unrelated = Tensor::<1>::random([37], burn::tensor::Distribution::Default, &device);
        let same = config
            .build_model_with_init(&device, Init::Keyed(key))
            .unwrap();
        let other = config
            .build_model_with_init(
                &device,
                Init::Keyed(super::super::noise::NoiseKey::new(102)),
            )
            .unwrap();
        let first_values = values(&first);
        assert_eq!(first_values.tensors, values(&same).tensors);
        assert_ne!(first_values.tensors, values(&other).tensors);

        for (parameter, bound) in first_values.tensors.iter().zip(&first_values.bounds) {
            assert!(parameter.iter().all(|value| value.abs() <= *bound));
        }

        let pixel_config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            obs_dim: crate::config::Field::Set(192),
            pixel: crate::config::Field::Set(Some((3, 8, 8))),
            ..Default::default()
        }])
        .unwrap();
        let pixel_model = pixel_config
            .build_model_with_init(&device, Init::Keyed(key))
            .unwrap();
        let pixel_values = values(&pixel_model);
        assert_ne!(pixel_values.tensors.len(), 0);
        for (parameter, bound) in pixel_values.tensors.iter().zip(&pixel_values.bounds) {
            assert!(parameter.iter().all(|value| value.abs() <= *bound));
        }
    }

    #[test]
    fn same_revision_with_different_semantic_config_is_rejected() {
        let device = Device::flex();
        let first_config = ConfigInput::resolve_layers(&[]).unwrap();
        let second_config = ConfigInput::resolve_layers(&[ConfigInput {
            unimix: crate::config::Field::Set(0.25),
            ..Default::default()
        }])
        .unwrap();
        let first = keyed_model(&first_config, &device, 0x5a);
        let mut second = keyed_model(&second_config, &device, 0x5b);
        second.revision = first.revision;
        let carry = first.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let observation = Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 4]), &device);
        assert!(matches!(
            second.observe(&carry, observation.clone(), Noise::Compat),
            Err(ModelError::SemanticIdentityMismatch)
        ));
        let posterior = first
            .observe(&carry, observation, keyed_noise(0x5a))
            .unwrap();
        let action = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 2]), &device);
        assert!(matches!(
            second.advance(&posterior, action.clone()),
            Err(ModelError::SemanticIdentityMismatch)
        ));
        assert!(matches!(
            second.reconstruct(&posterior),
            Err(ModelError::SemanticIdentityMismatch)
        ));
        assert!(matches!(
            second.forecast_mean_field(
                &posterior,
                Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device)
            ),
            Err(ModelError::SemanticIdentityMismatch)
        ));
        assert!(matches!(
            second.forecast_sampled(
                &posterior,
                Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device),
                NonZeroUsize::new(1).unwrap(),
                Noise::Compat
            ),
            Err(ModelError::SemanticIdentityMismatch)
        ));
    }

    #[test]
    #[cfg(feature = "training")]
    fn posterior_checks_autodiff_context_separately_from_device_equality() {
        let device = Device::flex().autodiff();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0xad);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let observation = Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 4]), &device);
        let mut posterior = model
            .observe(&carry, observation, keyed_noise(0xad))
            .unwrap();
        posterior.autodiff = false;
        let actions = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device);
        assert!(matches!(
            model.forecast_mean_field(&posterior, actions),
            Err(ModelError::DeviceMismatch)
        ));
    }

    #[test]
    fn keyed_sampling_tracks_recurrent_time() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 9);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(9),
            stream: super::super::noise::StreamId::new(2),
        };
        let observation = || Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 4]), &device);
        let first = model.observe(&carry, observation(), noise).unwrap();
        assert_eq!(first.step, 0);
        let action = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 2]), &device);
        let next = model.advance(&first, action).unwrap();
        assert_eq!(next.step, 1);
        let second = model.observe(&next, observation(), noise).unwrap();
        assert_eq!(second.step, 1);
    }

    #[test]
    fn cloned_models_repeat_keyed_samples_and_mark_updated_rejects_old_state() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let mut model = keyed_model(&config, &device, 411);
        let twin = model.clone();
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let observation =
            || Tensor::from_data(TensorData::new(vec![0.2, -0.1, 0.3, 0.7], [1, 4]), &device);
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(91),
            stream: super::super::noise::StreamId::new(8),
        };
        let first = model.observe(&carry, observation(), noise).unwrap();
        let second = twin.observe(&carry, observation(), noise).unwrap();
        assert_eq!(tensor_bits(first.z.clone()), tensor_bits(second.z));

        let old_revision = model.revision();
        model.mark_updated();
        assert_ne!(model.revision(), old_revision);
        assert!(matches!(
            model.observe(&carry, observation(), noise),
            Err(ModelError::StaleCarry)
        ));
    }

    #[test]
    fn compatibility_observe_and_sampled_forecast_remain_callable() {
        // Compatibility initialization and `Noise::Compat` draw from Flex's global RNG.
        let _rng = crate::internal::test_rng::FlexRngGuard::lock();
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = Model::build(&config, &device).unwrap();
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let posterior = model
            .observe(
                &carry,
                Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
                Noise::Compat,
            )
            .unwrap();
        let forecast = model
            .forecast_sampled(
                &posterior,
                Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device),
                NonZeroUsize::new(1).unwrap(),
                Noise::Compat,
            )
            .unwrap();
        assert_eq!(forecast.future_latents.dims(), [1, 1, 1, 64]);
    }

    #[test]
    fn public_losses_match_compat_sequence_with_resolved_objective_bits() {
        use super::super::noise::UniformSource;
        use crate::data::TransitionBatchInput;

        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 27);
        let batch = config
            .validate_batch(TransitionBatchInput::new(
                BatchShape::new(1, 2, 4, 2),
                vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
                vec![1.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.1],
                vec![1.0, 1.0],
                vec![1.0, 1.0],
            ))
            .unwrap();
        let objective = Objective::default();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(27),
            stream: super::super::noise::StreamId::new(8),
        };
        let actual = model.losses(&batch, &objective, noise).unwrap();
        let n = batch.batch_size();
        let t = batch.steps();
        let observations = Tensor::from_data(
            TensorData::new(batch.observations().to_vec(), [n, t, 4]),
            &device,
        );
        let actions = Tensor::from_data(
            TensorData::new(batch.actions().to_vec(), [n, t, 2]),
            &device,
        );
        let rewards = Tensor::from_data(
            TensorData::new(batch.rewards().to_vec(), [n, t, 1]),
            &device,
        );
        let continues = Tensor::from_data(
            TensorData::new(batch.continues().to_vec(), [n, t, 1]),
            &device,
        );
        let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
        let legacy_config = config.legacy(&objective);
        let mut source = super::super::noise::sequence_rng(noise);
        let expected = super::super::legacy::run_sequence(
            model.inner(),
            &legacy_config,
            super::super::legacy::SequenceInputs {
                observations: &observations,
                actions: &actions,
                rewards: &rewards,
                continues: &continues,
                mask: &mask,
            },
            t,
            || source.uniform_f32(),
            &device,
        )
        .unwrap();
        assert_eq!(
            tensor_bits(actual.reconstruction.clone()),
            tensor_bits(expected.recon)
        );
        assert_eq!(tensor_bits(actual.kl.clone()), tensor_bits(expected.kl));

        let identity = model.shape.config_digest;
        let changed_objective = Objective::new(100.0, 0.8, 1.7).unwrap();
        let changed = model.losses(&batch, &changed_objective, noise).unwrap();
        assert_ne!(tensor_bits(actual.kl), tensor_bits(changed.kl));
        assert_eq!(model.shape.config_digest, identity);
        assert_eq!(config.legacy(&changed_objective).kl_scale, 1.7);
    }

    #[test]
    fn mean_field_observation_returns_unimixed_probabilities_and_uses_history() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let model = config
            .build_model_with_init(
                &device,
                Init::Keyed(super::super::noise::NoiseKey::new(121)),
            )
            .unwrap();
        let initial = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let features = Tensor::from_data(TensorData::new(vec![0.2; 8], [1, 8]), &device);
        let direct_logits = model
            .inner
            .posterior
            .forward(Tensor::cat(vec![initial.h.clone(), features.clone()], 1))
            .reshape([1, 2, 3]);
        let expected = crate::distributions::soft_latent_unimix(direct_logits, model.shape.unimix);
        let mean_field = model
            .observe_features_mean_field(&initial, features.clone())
            .unwrap();
        assert_eq!(bits(expected), bits(mean_field.z.clone()));

        let action = Tensor::from_data(TensorData::new(vec![0.7, -0.4], [1, 2]), &device);
        let after_history = model.advance(&mean_field, action).unwrap();
        let history_logits = model
            .inner
            .posterior
            .forward(Tensor::cat(
                vec![after_history.h.clone(), features.clone()],
                1,
            ))
            .reshape([1, 2, 3]);
        let history_expected =
            crate::distributions::soft_latent_unimix(history_logits, model.shape.unimix);
        let history_mean_field = model
            .observe_features_mean_field(&after_history, features)
            .unwrap();
        assert_eq!(bits(history_expected), bits(history_mean_field.z.clone()));
        assert_ne!(bits(mean_field.z), bits(history_mean_field.z));
    }

    #[test]
    fn keyed_losses_use_the_23_bit_transform_instead_of_rand_conversion() {
        use super::super::noise::UniformSource;
        use crate::data::TransitionBatchInput;
        use rand::RngExt;

        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(8),
            classes: crate::config::Field::Set(64),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 23);
        let batch = config
            .validate_batch(TransitionBatchInput::new(
                BatchShape::new(1, 2, 4, 2),
                vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
                vec![1.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.1],
                vec![1.0, 1.0],
                vec![1.0, 1.0],
            ))
            .unwrap();
        let objective = Objective::default();
        let legacy_config = config.legacy(&objective);

        // Find a keyed draw pair that lands on opposite sides of a posterior
        // sampling boundary. This keeps the assertion about sampled latents,
        // rather than differences in float encodings alone.
        let first_observation = Tensor::from_data(
            TensorData::new(batch.observations()[..4].to_vec(), [1, 4]),
            &device,
        );
        let feature = model.inner().encoder.forward(first_observation);
        let posterior_logits = model
            .inner()
            .posterior
            .forward(Tensor::cat(
                vec![Tensor::zeros([1, config.hidden()], &device), feature],
                1,
            ))
            .reshape([1, legacy_config.groups, legacy_config.classes]);
        let probabilities =
            crate::distributions::soft_latent_unimix(posterior_logits, legacy_config.unimix)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        let mut noise = None;
        'search: for seed in 0..1_000_000 {
            let candidate = Noise::Keyed {
                key: super::super::noise::NoiseKey::new(seed),
                stream: super::super::noise::StreamId::new(8),
            };
            let mut keyed = super::super::noise::sequence_rng(candidate);
            let mut rand_converted = super::super::noise::sequence_rng(candidate);
            for group in 0..legacy_config.groups {
                let keyed_draw = keyed.uniform_f32();
                let rand_draw = rand_converted.random::<f32>();
                if keyed_draw == rand_draw {
                    continue;
                }
                let mut cumulative = 0.0;
                for class in 0..legacy_config.classes {
                    cumulative += probabilities[group * legacy_config.classes + class];
                    if (keyed_draw < cumulative) != (rand_draw < cumulative) {
                        noise = Some(candidate);
                        break 'search;
                    }
                }
            }
        }
        let noise = noise.expect("key search should cross a posterior sampling boundary");
        let actual = model.losses(&batch, &objective, noise).unwrap();
        let n = batch.batch_size();
        let t = batch.steps();
        let observations = Tensor::from_data(
            TensorData::new(batch.observations().to_vec(), [n, t, 4]),
            &device,
        );
        let actions = Tensor::from_data(
            TensorData::new(batch.actions().to_vec(), [n, t, 2]),
            &device,
        );
        let rewards = Tensor::from_data(
            TensorData::new(batch.rewards().to_vec(), [n, t, 1]),
            &device,
        );
        let continues = Tensor::from_data(
            TensorData::new(batch.continues().to_vec(), [n, t, 1]),
            &device,
        );
        let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
        let mut keyed_rng = super::super::noise::sequence_rng(noise);
        let rand_converted = super::super::legacy::run_sequence(
            model.inner(),
            &legacy_config,
            super::super::legacy::SequenceInputs {
                observations: &observations,
                actions: &actions,
                rewards: &rewards,
                continues: &continues,
                mask: &mask,
            },
            t,
            || keyed_rng.random::<f32>(),
            &device,
        )
        .unwrap();

        assert!(
            tensor_bits(actual.reconstruction) != tensor_bits(rand_converted.recon)
                || tensor_bits(actual.kl) != tensor_bits(rand_converted.kl),
            "keyed losses must differ from Rand's conversion of the same keyed words"
        );
    }

    #[test]
    fn changing_objective_does_not_invalidate_a_carry() {
        use crate::data::TransitionBatchInput;

        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 61);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let batch = config
            .validate_batch(TransitionBatchInput::new(
                BatchShape::new(1, 1, 4, 2),
                vec![0.1, 0.2, 0.3, 0.4],
                vec![1.0, 0.0],
                vec![0.0],
                vec![1.0],
                vec![1.0],
            ))
            .unwrap();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(27),
            stream: super::super::noise::StreamId::new(8),
        };

        let _ = model.losses(&batch, &Objective::default(), noise).unwrap();
        let _ = model
            .losses(&batch, &Objective::new(1.0, 0.5, 1.5).unwrap(), noise)
            .unwrap();

        let posterior = model
            .observe(
                &carry,
                Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
                noise,
            )
            .unwrap();
        let next = model
            .advance(
                &posterior,
                Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 2]), &device),
            )
            .unwrap();
        assert_eq!(next.revision(), model.revision());
    }

    /// Fixed-input oracle for the public legacy-batch losses: `losses` and `losses_with_features`
    /// on a keyed model under `Noise::Keyed`, at `T = 1` and at `T = 2` with a masked tail, pinning
    /// the reconstruction and KL bits and, with `training`, every parameter and input gradient.
    /// Recorded before the trimmed teacher-forced core replaced the two-pass legacy route.
    fn legacy_batch_oracle(device: &Device) -> String {
        use crate::data::TransitionBatchInput;
        #[cfg(feature = "training")]
        fn fnv(hash: &mut u64, words: Vec<u32>) {
            for word in words {
                for byte in word.to_le_bytes() {
                    *hash ^= u64::from(byte);
                    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(6),
            groups: crate::config::Field::Set(3),
            classes: crate::config::Field::Set(4),
            feature: crate::config::Field::Set(5),
            unimix: crate::config::Field::Set(0.1),
            ..Default::default()
        }])
        .expect("oracle configuration is valid");
        let model = config
            .build_model_with_init(device, Init::Keyed(super::super::noise::NoiseKey::new(311)))
            .expect("oracle model construction succeeds");
        let objective = Objective::default();
        let mut report = String::new();
        for (steps, mask) in [(1, vec![1.0, 1.0]), (2, vec![1.0, 1.0, 1.0, 0.0])] {
            let rows = 2 * steps;
            let ramp = |len: usize, offset: f32| {
                (0..len)
                    .map(|index| (index as f32 * 0.37 + offset).sin() * 0.9)
                    .collect::<Vec<f32>>()
            };
            let mut actions = vec![0.0; rows * 2];
            for row in 0..rows {
                actions[row * 2 + row % 2] = 1.0;
            }
            let batch = config
                .validate_batch(TransitionBatchInput::new(
                    BatchShape::new(2, steps, 4, 2),
                    ramp(rows * 4, 0.1),
                    actions,
                    ramp(rows, 1.3),
                    vec![1.0; rows],
                    mask,
                ))
                .expect("oracle batch is valid");
            let noise = Noise::Keyed {
                key: super::super::noise::NoiseKey::new(29),
                stream: super::super::noise::StreamId::new(steps as u64),
            };
            let features = Tensor::<3>::from_data(
                TensorData::new(
                    ramp(rows * config.feature_dim(), 0.7),
                    [2, steps, config.feature_dim()],
                ),
                device,
            );
            let features = if device.is_autodiff() {
                features.require_grad()
            } else {
                features
            };
            for (name, losses) in [
                (
                    "losses",
                    model
                        .losses(&batch, &objective, noise)
                        .expect("oracle loss succeeds"),
                ),
                (
                    "losses_with_features",
                    model
                        .losses_with_features(&batch, features.clone(), &objective, noise)
                        .expect("oracle feature loss succeeds"),
                ),
            ] {
                report.push_str(&format!(
                    "T={steps} {name} recon={:08x} kl={:08x}",
                    tensor_bits(losses.reconstruction.clone())[0],
                    tensor_bits(losses.kl.clone())[0]
                ));
                #[cfg(feature = "training")]
                if device.is_autodiff() {
                    use burn::module::{Module, ModuleVisitor, Param};
                    struct Digest<'a> {
                        grads: &'a burn::tensor::Gradients,
                        hash: u64,
                    }
                    impl ModuleVisitor for Digest<'_> {
                        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                            match param.val().grad(self.grads) {
                                Some(grad) => fnv(&mut self.hash, tensor_bits(grad)),
                                None => fnv(&mut self.hash, vec![u32::MAX]),
                            }
                        }
                    }
                    let grads = (losses.reconstruction + losses.kl).backward();
                    let mut digest = Digest {
                        grads: &grads,
                        hash: 0xcbf2_9ce4_8422_2325,
                    };
                    model.inner().visit(&mut digest);
                    if name == "losses_with_features" {
                        fnv(
                            &mut digest.hash,
                            tensor_bits(
                                features
                                    .grad(&grads)
                                    .expect("features require gradients on autodiff device"),
                            ),
                        );
                    }
                    report.push_str(&format!(" grads={:016x}", digest.hash));
                }
                report.push('\n');
            }
        }
        report
    }

    /// `losses` uploads the observations once, encodes them in one pass and reuses the upload as
    /// reconstruction targets; on an autodiff device it equals the public attached-feature path
    /// over the same flattened encoding in loss and in every parameter gradient, bit for bit.
    #[cfg(feature = "training")]
    #[test]
    fn losses_equal_attached_flattened_features_in_value_and_gradient() {
        use crate::data::{TransitionBatchInput, ValidatedBatch};
        use burn::module::{Module, ModuleVisitor, Param};

        struct Grads<'a> {
            grads: &'a burn::tensor::Gradients,
            bits: Vec<Vec<u32>>,
        }
        impl ModuleVisitor for Grads<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.bits
                    .push(param.val().grad(self.grads).map(bits).unwrap_or_default());
            }
        }

        let device = Device::flex().autodiff();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            unimix: crate::config::Field::Set(0.1),
            ..Default::default()
        }])
        .unwrap();
        let model = config
            .build_model_with_init(&device, Init::Keyed(super::super::noise::NoiseKey::new(73)))
            .unwrap();
        let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(3, 4, 4, 2),
            (0..48).map(|i| (i as f32 * 0.37).sin()).collect(),
            (0..24).map(|i| (i % 2) as f32).collect(),
            (0..12).map(|i| i as f32 / 10.0).collect(),
            vec![1.0; 12],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        ))
        .unwrap();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(74),
            stream: super::super::noise::StreamId::new(5),
        };
        let run = |losses: DynamicsLosses| {
            let values = (bits(losses.reconstruction.clone()), bits(losses.kl.clone()));
            let grads = (losses.reconstruction + losses.kl).backward();
            let mut visitor = Grads {
                grads: &grads,
                bits: Vec::new(),
            };
            model.inner().visit(&mut visitor);
            (values, visitor.bits)
        };
        let direct = run(model.losses(&batch, &Objective::default(), noise).unwrap());
        let features = model
            .encode_sequence_values(&model.upload_observations(&batch, &device))
            .unwrap();
        let attached = run(model
            .losses_with_features(&batch, features, &Objective::default(), noise)
            .unwrap());
        assert!(direct.1.iter().any(|grad| !grad.is_empty()));
        assert_eq!(direct, attached);
    }

    /// Legacy masks only weight the loss terms: unlike transition batches, which must be right
    /// padded and zero their invalid inputs, a legacy batch may mask a middle step, and that
    /// step still draws its latent and advances the recurrence into the next valid step.
    #[test]
    fn legacy_masked_middle_step_still_feeds_the_recurrence() {
        use crate::data::TransitionBatchInput;
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(6),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(5),
            ..Default::default()
        }])
        .unwrap();
        let model = config
            .build_model_with_init(&device, Init::Keyed(super::super::noise::NoiseKey::new(41)))
            .unwrap();
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(42),
            stream: super::super::noise::StreamId::new(1),
        };
        let losses = |delta: &[f32], mask: [f32; 3]| {
            let batch = config
                .validate_batch(TransitionBatchInput::new(
                    BatchShape::new(1, 3, 4, 2),
                    (0..12).map(|index| (index as f32 * 0.37).sin()).collect(),
                    vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                    vec![0.0; 3],
                    vec![1.0; 3],
                    mask.to_vec(),
                ))
                .unwrap();
            // The middle step's features move by `delta`; the others stay fixed.
            let features = (0..15)
                .map(|index| {
                    (index as f32 * 0.29).cos()
                        + if index / 5 == 1 {
                            delta[index % 5]
                        } else {
                            0.0
                        }
                })
                .collect::<Vec<f32>>();
            let features = Tensor::from_data(TensorData::new(features, [1, 3, 5]), &device);
            let losses = model
                .losses_with_features(&batch, features, &Objective::default(), noise)
                .unwrap();
            (
                tensor_bits(losses.reconstruction)[0],
                tensor_bits(losses.kl)[0],
            )
        };
        // Opposite moves of the masked middle step's features select different latents there,
        // which reach the last step only through the recurrence and change its terms.
        let (up, down) = ([30.0; 5], [-30.0; 5]);
        assert_ne!(losses(&up, [1.0, 0.0, 1.0]), losses(&down, [1.0, 0.0, 1.0]));
        // With the last step masked too, nothing downstream is scored and the moves change nothing.
        let first_only = losses(&[0.0; 5], [1.0, 0.0, 0.0]);
        assert_eq!(losses(&up, [1.0, 0.0, 0.0]), first_only);
        assert_eq!(losses(&down, [1.0, 0.0, 0.0]), first_only);
    }

    #[test]
    fn legacy_batch_losses_match_the_recorded_oracle() {
        let report = legacy_batch_oracle(&Device::flex());
        println!("{report}");
        crate::internal::golden::assert_report(
            "legacy batch losses",
            &report,
            &[
                (
                    "x86_64-fma",
                    "\
                     T=1 losses recon=3ea51b03 kl=3dccccce\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f3\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a7\n",
                ),
                (
                    "aarch64-neon",
                    "\
                     T=1 losses recon=3ea51b03 kl=3dccccce\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f3\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a7\n",
                ),
            ],
        );
    }

    #[cfg(feature = "training")]
    #[test]
    fn legacy_batch_gradients_match_the_recorded_oracle() {
        let report = legacy_batch_oracle(&Device::flex().autodiff());
        println!("{report}");
        // The T=2 `losses` digest was re-recorded for single-pass encoding: its one flattened
        // encoder pass reassociates the encoder weight gradient while the losses keep their bits;
        // the attached-features rows, encoded outside the loss, are unchanged.
        crate::internal::golden::assert_report(
            "legacy batch gradients",
            &report,
            &[
                (
                    "x86_64-fma",
                    "\
                     T=1 losses recon=3ea51b03 kl=3dccccce grads=9a4de38622b0a58d\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce grads=beb96e01d2c07a54\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f2 grads=9bf49bbe4a6abe6d\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a8 grads=a3128b8131332696\n",
                ),
                (
                    "aarch64-neon",
                    "\
                     T=1 losses recon=3ea51b03 kl=3dccccce grads=16e972540ac80e25\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce grads=ad06778d1bfe2717\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f2 grads=a41614d3882e2180\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a8 grads=36a1fa1745f737e1\n",
                ),
            ],
        );
    }

    fn tensor_bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("tensor data contains f32 values")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }
}

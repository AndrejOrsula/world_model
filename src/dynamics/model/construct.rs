use burn::tensor::DType;

use super::{
    Device, Dynamics, DynamicsConfig, Init, Model, ModelShape, ResolvedConfig, WeightRevision,
};
use crate::dynamics::noise::StreamId;
#[cfg(feature = "checkpoint")]
use crate::dynamics::snapshot::ProducerInput;
use crate::error::ConfigError;
#[cfg(feature = "checkpoint")]
use crate::error::SnapshotError;
#[cfg(feature = "checkpoint")]
use crate::snapshot::Checkpoint;
#[cfg(feature = "checkpoint")]
use crate::snapshot::SnapshotLimits;

impl Model {
    pub(crate) fn build(config: &ResolvedConfig, device: &Device) -> Result<Self, ConfigError> {
        check_f32_device(device)?;
        let raw = config.model_config();
        let legacy = Dynamics::new(&raw, device)?;
        Ok(Self::from_resolved(legacy, config, &raw))
    }

    pub(super) fn from_resolved(
        inner: Dynamics,
        config: &ResolvedConfig,
        raw: &DynamicsConfig,
    ) -> Self {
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

    pub(super) fn from_inner(inner: Dynamics, shape: ModelShape) -> Self {
        Self {
            inner,
            revision: super::next_revision(),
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
        self.revision = super::next_revision();
    }
    /// Serialize the weights with a manifest recording the resolved configuration and the current
    /// revision, which [`Self::load_checkpoint_trusted`] restores.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Store`] if weight serialization fails, [`SnapshotError::Limit`] if
    /// the payload exceeds [`SnapshotLimits::default`], [`SnapshotError::Weights`] if a weight is
    /// non-finite, or another [`SnapshotError`] if the manifest fails its own validation.
    #[cfg(feature = "checkpoint")]
    pub fn save_checkpoint(&self) -> Result<Checkpoint, SnapshotError> {
        let weights =
            crate::internal::record::save_weights(&self.inner).map_err(SnapshotError::Store)?;
        crate::dynamics::snapshot::inference_checkpoint(
            self.revision.0,
            &self.shape.resolved,
            weights,
            ProducerInput {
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

    /// Load a checkpoint with [`SnapshotLimits::default`] and assign a fresh revision, so the
    /// loaded model accepts no existing carry or posterior; see [`Self::load_checkpoint_trusted`].
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::ConfigMismatch`] when `config` differs from the manifest's
    /// configuration, [`SnapshotError::Weights`] when weight names or shapes do not match the
    /// model, [`SnapshotError::Config`] when `device` is not configured for `f32`, or another
    /// [`SnapshotError`] when the manifest or payload fails validation.
    #[cfg(feature = "checkpoint")]
    pub fn load_checkpoint(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: Checkpoint,
    ) -> Result<Self, SnapshotError> {
        Self::load_checkpoint_impl(config, device, checkpoint, SnapshotLimits::default(), false)
    }

    /// Load a checkpoint with explicit resource limits and assign a fresh revision.
    #[cfg(feature = "checkpoint")]
    pub fn load_checkpoint_with_limits(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: Checkpoint,
        limits: SnapshotLimits,
    ) -> Result<Self, SnapshotError> {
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
        checkpoint: Checkpoint,
    ) -> Result<Self, SnapshotError> {
        Self::load_checkpoint_impl(config, device, checkpoint, SnapshotLimits::default(), true)
    }

    #[cfg(feature = "checkpoint")]
    pub(super) fn load_checkpoint_impl(
        config: &ResolvedConfig,
        device: &Device,
        checkpoint: Checkpoint,
        limits: SnapshotLimits,
        restore_revision: bool,
    ) -> Result<Self, SnapshotError> {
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
            return Err(SnapshotError::ConfigMismatch);
        }
        let revision =
            u128::from_str_radix(&dto.model_revision, 16).map_err(|_| SnapshotError::Manifest {
                reason: "invalid model revision".into(),
            })?;
        let applied =
            crate::internal::record::load_weights(&mut model.inner, checkpoint.into_weights())
                .map_err(SnapshotError::Store)?;
        if !applied {
            return Err(SnapshotError::Weights {
                reason: "weight names or shapes do not match the model",
            });
        }
        if restore_revision {
            model.revision = WeightRevision(revision);
        }
        Ok(model)
    }
}

impl ResolvedConfig {
    /// Build a model with the backend's seeded compatibility initializers.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Invalid`] when `device` is not
    /// configured for `f32` floats, the only precision dynamics model v1 supports.
    pub fn build_model(&self, device: &Device) -> Result<Model, ConfigError> {
        Model::build(self, device)
    }

    /// Build a model with the selected initializer.
    ///
    /// # Errors
    ///
    /// As [`Self::build_model`].
    pub fn build_model_with_init(&self, device: &Device, init: Init) -> Result<Model, ConfigError> {
        let Init::Keyed(key) = init else {
            return self.build_model(device);
        };
        check_f32_device(device)?;
        let raw = self.model_config();
        let inner = Dynamics::new_keyed(&raw, device, key, StreamId::new(0x494e_4954))?;
        Ok(Model::from_resolved(inner, self, &raw))
    }
}

fn check_f32_device(device: &Device) -> Result<(), ConfigError> {
    let dtype: DType = device.settings().float_dtype.into();
    if dtype != DType::F32 {
        return Err(ConfigError::Invalid {
            field: "device float dtype",
            reason: "must be f32",
        });
    }
    Ok(())
}

pub(super) fn zero_invalid_rows(values: &[f32], valid: &[bool], width: usize) -> Vec<f32> {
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

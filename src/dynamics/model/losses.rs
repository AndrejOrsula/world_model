use super::{
    Device, DynamicsLosses, Model, ModelError, Noise, Objective, PreparedTransitions, StepInputs,
    Tensor, TensorData, ValidatedBatch, ValidatedTransitionBatch, construct,
};
use crate::dynamics::losses::SequenceObjectiveLosses;
use crate::dynamics::noise::UniformSource as _;
use crate::dynamics::sequence_objective::SequenceInputs;

impl Model {
    /// Compute the full five-term dynamics model sequence objective over an aligned legacy batch.
    ///
    /// The mask weights losses only: masked rows still draw latents and advance recurrent state.
    /// Every batch row must describe one episode. If a continuation target is zero before the
    /// final step, later steps in that row must have zero mask. The returned reconstruction,
    /// reward, KL, and continuation terms are normalized by the mask sum (floored at one);
    /// open-loop reconstruction is normalized by the predicted rows' mask sum (also floored at
    /// one). `overshoot_warmup` posterior steps precede the open-loop prior rollout.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when observation or action widths do not match this model;
    /// [`ModelError::InvalidInput`] when the window crosses an episode boundary before a later
    /// weighted step or a categorical reward target is non-finite; [`ModelError::Limit`] when
    /// categorical two-hot reward targets exceed representable limits; and
    /// [`ModelError::TensorReadback`] when required host readback fails.
    pub fn sequence_objective_losses(
        &self,
        batch: &ValidatedBatch,
        objective: &Objective,
        overshoot_warmup: usize,
        noise: Noise,
    ) -> Result<SequenceObjectiveLosses, ModelError> {
        self.check_batch_dimensions(batch)?;
        let n = batch.batch_size();
        let t = batch.steps();
        let device = self.device();
        let observations = self.upload_observations(batch, &device);
        let actions = Tensor::from_data(
            TensorData::new(batch.actions().to_vec(), [n, t, self.shape.actions]),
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
        let config = self.shape.resolved.legacy(objective);
        let mut source = crate::dynamics::noise::sequence_rng(noise);
        let losses = crate::dynamics::sequence_objective::run_sequence(
            self.inner(),
            &config,
            SequenceInputs {
                observations: &observations,
                actions: &actions,
                rewards: &rewards,
                continues: &continues,
                mask: &mask,
            },
            overshoot_warmup,
            || source.uniform_f32(),
            &device,
        )?;
        Ok(SequenceObjectiveLosses {
            reconstruction: losses.recon,
            reward: losses.reward,
            kl: losses.kl,
            open_loop: losses.open_loop,
            continuation: losses.continue_loss,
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
    pub(super) fn sequence_losses(
        &self,
        batch: &ValidatedBatch,
        observations: Tensor<3>,
        features: Tensor<3>,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        use crate::dynamics::noise::UniformSource as _;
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
        let mut source = crate::dynamics::noise::sequence_rng(noise);
        let config = self.shape.resolved.legacy(objective);
        let (reconstruction, kl) = crate::dynamics::core::sequence_reconstruction_kl(
            self.inner(),
            &config,
            StepInputs {
                observations: &observations,
                actions: &actions,
                mask: &mask,
                features: Some(&features),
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
        let observations =
            construct::zero_invalid_rows(batch.observations(), batch.valid(), self.shape.obs);
        let observations = Tensor::from_data(
            TensorData::new(observations, [n, t, self.shape.obs]),
            &device,
        );
        let actions =
            construct::zero_invalid_rows(batch.actions(), batch.valid(), self.shape.actions);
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

    pub(super) fn check_prepared(&self, batch: &PreparedTransitions) -> Result<(), ModelError> {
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

    pub(super) fn prepared_losses_with_features(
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
        let (reconstruction, kl) = crate::dynamics::core::reconstruction_kl(
            self.inner(),
            &config,
            StepInputs {
                observations: &batch.observations,
                actions: &batch.actions,
                mask: &mask,
                features: Some(&features),
            },
            &batch.reset,
            noise,
            batch.valid_rows,
            &device,
        )?;
        Ok(DynamicsLosses { reconstruction, kl })
    }

    pub(super) fn check_transition_batch(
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
    pub(super) fn encode_sequence_values(
        &self,
        observations: &Tensor<3>,
    ) -> Result<Tensor<3>, ModelError> {
        let [n, t, _] = observations.dims();
        self.check_input("observations", observations, &[n, t, self.shape.obs])?;
        Ok(crate::dynamics::core::encode_steps(
            self.inner(),
            observations.clone(),
        ))
    }
    /// Upload `batch`'s `[B, T, obs_dim]` observations to `device` once.
    pub(super) fn upload_observations(&self, batch: &ValidatedBatch, device: &Device) -> Tensor<3> {
        Tensor::from_data(
            TensorData::new(
                batch.observations().to_vec(),
                [batch.batch_size(), batch.steps(), self.shape.obs],
            ),
            device,
        )
    }
    pub(super) fn check_batch_dimensions(&self, batch: &ValidatedBatch) -> Result<(), ModelError> {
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
}

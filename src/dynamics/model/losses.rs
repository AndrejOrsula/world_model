use super::{
    Device, DynamicsLosses, Model, ModelError, Noise, Objective, PreparedTransitions, StepInputs,
    Tensor, TensorData, ValidatedBatch, ValidatedTransitionBatch, construct,
};
use crate::dynamics::losses::SequenceObjectiveLosses;
use crate::dynamics::noise::UniformSource as _;
use crate::dynamics::sequence_objective::SequenceInputs;

impl Model {
    /// Compute the five-term objective over an aligned legacy batch.
    ///
    /// The mask weights losses. Masked rows still draw latents and advance recurrence. Each row
    /// must describe one episode. After a zero continuation target, later masks must be zero.
    /// Reconstruction, reward, KL and continuation divide by `max(mask sum, 1)`. Open-loop
    /// reconstruction uses the predicted rows' mask sum with the same floor. The model runs
    /// `overshoot_warmup` posterior steps before the prior rollout.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] for mismatched observation/action widths. Returns
    /// [`ModelError::InvalidInput`] if a window crosses an episode boundary before a later weighted
    /// step or a categorical target is non-finite. Returns [`ModelError::Limit`] for
    /// unrepresentable categorical targets and [`ModelError::TensorReadback`] if host readback
    /// fails.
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

    /// Compute reconstruction and KL losses for a validated sequence batch.
    ///
    /// The mask weights losses. Masked steps still draw latents and advance recurrence. Batch
    /// widths must match this model. `objective` supplies KL shaping coefficients. Each term
    /// divides by `max(valid mask count, 1)`. An all-zero mask yields zero losses.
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

    /// Compute losses with attached features `[B, T, feature_dim]`. Observations remain targets.
    ///
    /// The legacy mask weights losses. Every row feeds the posterior and advances state. Features
    /// are not checked for finiteness. Every feature row, including masked rows, must be finite or
    /// losses may be non-finite.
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

    /// Legacy-batch objective for [`Model::losses`] and [`Model::losses_with_features`]. This
    /// reuses uploaded observations as reconstruction targets. Callers check batch dimensions and
    /// features.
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
        // Binary mask count is exact and matches an f32 device sum through 2^24 rows.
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

    /// Compute the v1 reconstruction+KL objective over successor-aligned data. It ignores sparse
    /// successor, reward and continuation labels. Valid prefixes and reset boundaries control
    /// recurrence. Terms average over valid rows.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] for observation/action width mismatches or
    /// [`ModelError::InvalidInput`] for an action-schema mismatch or no valid rows.
    pub fn losses_transitions(
        &self,
        batch: &ValidatedTransitionBatch,
        objective: &Objective,
        noise: Noise,
    ) -> Result<DynamicsLosses, ModelError> {
        self.losses_prepared(&self.prepare_transitions(batch)?, objective, noise)
    }

    /// [`Model::losses_transitions`] on a batch uploaded by [`Model::prepare_transitions`]. This
    /// avoids repeat host-to-device copies.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`], [`ModelError::InvalidInput`] or
    /// [`ModelError::DeviceMismatch`] if tensors or action schema mismatch this model.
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

    /// Compute reconstruction+KL with attached caller features `[B,T,feature_dim]`, keeping
    /// encoder parameters in the caller's graph.
    ///
    /// # Errors
    ///
    /// Returns [`Self::losses_transitions`] batch errors, or [`ModelError::Shape`],
    /// [`ModelError::InvalidInput`] or [`ModelError::DeviceMismatch`] if `features` have the wrong
    /// shape, dtype, device or autodiff mode.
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

    /// Upload validated transitions to this model's device once. See [`PreparedTransitions`].
    ///
    /// # Errors
    ///
    /// Same checks as [`Model::losses_transitions`]: widths and action schema must match, and the
    /// batch must contain a valid row.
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

use super::{
    Carry, ForecastLimits, Model, ModelError, Noise, NonZeroUsize, Posterior, Tensor,
    TransitionOutputs,
};

impl Model {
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
    /// Synchronous checks inspect tensor metadata only; they do not scan observation values.
    /// Validate caller-owned observation finiteness, value ranges, and schema before upload.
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
    ///
    /// Synchronous checks validate tensor metadata (shape, dtype, device, and autodiff mode) only;
    /// they do not scan observation values. Validate caller-owned observation finiteness, value
    /// ranges, and schema before upload.
    pub fn encode(&self, observations: Tensor<2>) -> Result<Tensor<2>, ModelError> {
        self.check_input(
            "observations",
            &observations,
            &[observations.dims()[0], self.shape.obs],
        )?;
        Ok(self.inner.encoder.forward(observations))
    }

    /// Assimilate caller-produced features with the model posterior.
    ///
    /// `features` must be an f32 tensor on the model's device and autodiff mode with shape
    /// `[B, feature_dim]`, where `B` matches `carry`. Synchronous checks inspect tensor metadata
    /// only; they do not scan feature values. Validate caller-produced feature finiteness, value
    /// ranges, and schema before upload.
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
        let draws = crate::dynamics::noise::inference_uniforms(
            noise,
            batch * self.shape.groups,
            carry.step,
            0,
            crate::dynamics::noise::NoisePurpose::Observe,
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
            crate::dynamics::core::append_action(posterior.z.clone(), actions),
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
        crate::dynamics::forecast::forecast_mean_field(self, posterior, actions, limits)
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
        crate::dynamics::forecast::forecast_sampled(
            self, posterior, actions, particles, noise, limits,
        )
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
}

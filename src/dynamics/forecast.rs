use super::carry::Posterior;
use super::model::Model;
use super::noise::Noise;
use crate::error::ModelError;
use burn::tensor::Tensor;
use std::mem::size_of;
use std::num::NonZeroUsize;

/// Caller-supplied admission limits for forecast outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(
    clippy::struct_field_names,
    reason = "Keep max_* names aligned with the forecast limits API."
)]
pub struct ForecastLimits {
    max_steps: usize,
    max_particles: usize,
    max_output_bytes: usize,
}

impl ForecastLimits {
    /// Creates limits for the forecast horizon, particle count, and combined output size in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] if any limit is zero.
    pub fn new(
        max_steps: usize,
        max_particles: usize,
        max_output_bytes: usize,
    ) -> Result<Self, ModelError> {
        if max_steps == 0 || max_particles == 0 || max_output_bytes == 0 {
            return Err(ModelError::InvalidInput("forecast limits must be nonzero"));
        }
        Ok(Self {
            max_steps,
            max_particles,
            max_output_bytes,
        })
    }

    /// The limits the forecast methods without `_with_limits` use: any horizon and particle
    /// count, and outputs up to `isize::MAX` bytes, the largest allocation Rust can address. These
    /// bound representability, not a workload; a caller that admits untrusted requests passes its
    /// own budget to a `_with_limits` method.
    #[must_use]
    pub const fn addressable() -> Self {
        Self {
            max_steps: usize::MAX,
            max_particles: usize::MAX,
            max_output_bytes: isize::MAX as usize,
        }
    }
}

/// Mean-field forecast outputs, with dimensions `[batch, horizon, width]`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct Forecast {
    /// Predicted observations, where `width` is the model observation size.
    pub future_observations: Tensor<3>,
    /// Flattened latent probabilities, where `width` is `groups * classes`.
    pub future_latents: Tensor<3>,
}

/// Sampled forecast outputs, with dimensions `[batch, particles, horizon, width]`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct SampledForecast {
    /// Predicted observations, where `width` is the model observation size.
    pub future_observations: Tensor<4>,
    /// Flattened one-hot latent samples, where `width` is `groups * classes`.
    pub future_latents: Tensor<4>,
}

pub(super) fn forecast_mean_field(
    model: &Model,
    from: &Posterior,
    actions: Tensor<3>,
    limits: ForecastLimits,
) -> Result<Forecast, ModelError> {
    let [batch, horizon, action_dim] = check_actions(model, from, &actions)?;
    let shape = model.shape();
    check_limits(limits, horizon, 1)?;
    let output_bytes = check_forecast_capacity(&[batch, horizon, shape.obs])?
        .checked_add(check_forecast_capacity(&[
            batch,
            horizon,
            shape.groups * shape.classes,
        ])?)
        .ok_or(ModelError::InvalidInput("forecast output size overflow"))?;
    check_output_limit(limits, output_bytes)?;
    from.step
        .checked_add(u64::try_from(horizon).map_err(|_| ModelError::Limit {
            what: "forecast step counter",
        })?)
        .ok_or(ModelError::Limit {
            what: "forecast step counter",
        })?;
    let first_action = actions
        .clone()
        .slice([0..batch, 0..1, 0..action_dim])
        .squeeze_dim::<2>(1);
    let mut h = model.inner().gru.step(
        super::core::append_action(from.z.clone(), first_action),
        from.h.clone(),
    );
    let mut observations = Vec::with_capacity(horizon);
    let mut latents = Vec::with_capacity(horizon);
    for t in 0..horizon {
        let prior =
            model
                .inner()
                .prior
                .forward(h.clone())
                .reshape([batch, shape.groups, shape.classes]);
        let z = crate::distributions::soft_latent_unimix(prior, shape.unimix);
        observations.push(
            model
                .inner()
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1))
                .reshape([batch, 1, shape.obs]),
        );
        latents.push(z.clone().reshape([batch, 1, shape.groups * shape.classes]));
        if t + 1 < horizon {
            let action = actions
                .clone()
                .slice([0..batch, t + 1..t + 2, 0..action_dim])
                .squeeze_dim::<2>(1);
            h = model
                .inner()
                .gru
                .step(super::core::append_action(z, action), h);
        }
    }
    Ok(Forecast {
        future_observations: Tensor::cat(observations, 1),
        future_latents: Tensor::cat(latents, 1),
    })
}

pub(super) fn forecast_sampled(
    model: &Model,
    from: &Posterior,
    actions: Tensor<3>,
    particles: NonZeroUsize,
    noise: Noise,
    limits: ForecastLimits,
) -> Result<SampledForecast, ModelError> {
    let [batch, horizon, action_dim] = check_actions(model, from, &actions)?;
    let shape = model.shape();
    let device = model.device();
    let particle_count = particles.get();
    check_limits(limits, horizon, particle_count)?;
    let output_bytes = check_forecast_capacity(&[batch, particle_count, horizon, shape.obs])?
        .checked_add(check_forecast_capacity(&[
            batch,
            particle_count,
            horizon,
            shape.groups * shape.classes,
        ])?)
        .ok_or(ModelError::InvalidInput("forecast output size overflow"))?;
    check_output_limit(limits, output_bytes)?;
    let lanes_per_particle = batch
        .checked_mul(shape.groups)
        .ok_or(ModelError::InvalidInput(
            "forecast random lane count overflow",
        ))?;
    let draws_per_step =
        lanes_per_particle
            .checked_mul(particle_count)
            .ok_or(ModelError::InvalidInput(
                "forecast random lane count overflow",
            ))?;
    from.step
        .checked_add(u64::try_from(horizon).map_err(|_| ModelError::Limit {
            what: "forecast step counter",
        })?)
        .ok_or(ModelError::Limit {
            what: "forecast step counter",
        })?;
    // Particles fold into the batch, particle-major: row `particle * batch + lane` rolls lane
    // `lane` of particle `particle`, so every network runs once per horizon step.
    let rows = batch * particle_count;
    let latent = shape.groups * shape.classes;
    let draws = forecast_draws(
        noise,
        lanes_per_particle,
        draws_per_step,
        particle_count,
        horizon,
        from.step,
        &device,
    )?;
    let actions = Tensor::cat(vec![actions; particle_count], 0);
    let action = |t: usize| {
        actions
            .clone()
            .slice([0..rows, t..t + 1, 0..action_dim])
            .squeeze_dim::<2>(1)
    };
    let mut h = model.inner().gru.step(
        super::core::append_action(
            Tensor::cat(vec![from.z.clone(); particle_count], 0),
            action(0),
        ),
        Tensor::cat(vec![from.h.clone(); particle_count], 0),
    );
    let mut outputs = Vec::with_capacity(horizon);
    let mut latents = Vec::with_capacity(horizon);
    for (t, draws) in draws.into_iter().enumerate() {
        let logits =
            model
                .inner()
                .prior
                .forward(h.clone())
                .reshape([rows, shape.groups, shape.classes]);
        let probs = crate::distributions::soft_latent_unimix(logits, shape.unimix).reshape([
            rows,
            shape.groups,
            shape.classes,
        ]);
        let z = crate::distributions::sample_categorical(probs, draws).reshape([rows, latent]);
        outputs.push(
            model
                .inner()
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1))
                .reshape([rows, 1, shape.obs]),
        );
        latents.push(z.clone().reshape([rows, 1, latent]));
        if t + 1 < horizon {
            h = model
                .inner()
                .gru
                .step(super::core::append_action(z, action(t + 1)), h);
        }
    }
    let lane_major = |steps: Vec<Tensor<3>>, width: usize| {
        Tensor::cat(steps, 1)
            .reshape([particle_count, batch, horizon, width])
            .swap_dims(0, 1)
    };
    Ok(SampledForecast {
        future_observations: lane_major(outputs, shape.obs),
        future_latents: lane_major(latents, latent),
    })
}

/// The forecast's categorical draws, one `[draws_per_step]` (`particles * lanes_per_particle`)
/// tensor per horizon step in particle-major order. Keyed draws address lane
/// `particle * lanes_per_particle + lane` at step `from_step + t + 1`; compatibility draws keep the
/// device-RNG call sequence of a particle-by-particle rollout (`particles * horizon` calls of
/// `lanes_per_particle` values, particle outermost), so a stateful backend stream yields the same
/// values in the same places.
fn forecast_draws(
    noise: Noise,
    lanes_per_particle: usize,
    draws_per_step: usize,
    particles: usize,
    horizon: usize,
    from_step: u64,
    device: &burn::tensor::Device,
) -> Result<Vec<Tensor<1>>, ModelError> {
    let draw = |count: usize, t: usize| {
        let step = u64::try_from(t)
            .ok()
            .and_then(|offset| from_step.checked_add(offset))
            .and_then(|step| step.checked_add(1))
            .ok_or(ModelError::Limit {
                what: "forecast step counter",
            })?;
        Ok(super::noise::inference_uniforms(
            noise,
            count,
            step,
            0,
            super::noise::NoisePurpose::Forecast,
            device,
        ))
    };
    match noise {
        Noise::Keyed { .. } => (0..horizon).map(|t| draw(draws_per_step, t)).collect(),
        Noise::Compat => {
            let per_particle = (0..particles)
                .map(|_| {
                    (0..horizon)
                        .map(|t| draw(lanes_per_particle, t))
                        .collect::<Result<Vec<_>, ModelError>>()
                })
                .collect::<Result<Vec<_>, ModelError>>()?;
            Ok((0..horizon)
                .map(|t| {
                    Tensor::cat(
                        per_particle.iter().map(|steps| steps[t].clone()).collect(),
                        0,
                    )
                })
                .collect())
        }
    }
}

fn check_actions(
    model: &Model,
    from: &Posterior,
    actions: &Tensor<3>,
) -> Result<[usize; 3], ModelError> {
    let dims = actions.dims();
    let [_, horizon, _] = dims;
    if horizon == 0 {
        return Err(ModelError::Shape {
            field: "forecast.actions",
            expected: vec![from.batch_size(), 1, model.shape().actions],
            actual: dims.to_vec(),
        });
    }
    model.check_input(
        "forecast.actions",
        actions,
        &[from.batch_size(), horizon.max(1), model.shape().actions],
    )?;
    Ok(dims)
}

/// Reject tensor shapes whose byte size cannot be represented by a host allocation.
/// This is a representability bound, not a workload budget; consumers still own
/// practical batch, particle, horizon and memory admission limits.
fn check_forecast_capacity(shape: &[usize]) -> Result<usize, ModelError> {
    let elements = shape
        .iter()
        .try_fold(1usize, |size, dimension| size.checked_mul(*dimension));
    let Some(bytes) = elements.and_then(|count| count.checked_mul(size_of::<f32>())) else {
        return Err(ModelError::InvalidInput("forecast output size overflow"));
    };
    if bytes > isize::MAX as usize {
        return Err(ModelError::InvalidInput(
            "forecast output exceeds addressable memory",
        ));
    }
    Ok(bytes)
}

fn check_limits(
    limits: ForecastLimits,
    horizon: usize,
    particles: usize,
) -> Result<(), ModelError> {
    if horizon > limits.max_steps {
        return Err(ModelError::Limit {
            what: "forecast steps",
        });
    }
    if particles > limits.max_particles {
        return Err(ModelError::Limit {
            what: "forecast particles",
        });
    }
    Ok(())
}

fn check_output_limit(limits: ForecastLimits, bytes: usize) -> Result<(), ModelError> {
    if bytes > limits.max_output_bytes {
        return Err(ModelError::Limit {
            what: "forecast output bytes",
        });
    }
    Ok(())
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use crate::dynamics::config::ConfigInput;
    use burn::tensor::{Device, TensorData};

    fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("test tensors contain f32 data")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// A model with keyed initialization, which leaves Flex's global RNG alone.
    fn keyed_model(
        config: &crate::dynamics::config::ResolvedConfig,
        device: &Device,
        key: u64,
    ) -> Model {
        config
            .build_model_with_init(
                device,
                crate::dynamics::model::Init::Keyed(super::super::noise::NoiseKey::new(key)),
            )
            .expect("a resolved configuration should build a keyed model")
    }

    #[test]
    fn mean_field_forecast_matches_reference_scorer_bit_exactly() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0xfeed_0123);
        let obs = Tensor::from_data(TensorData::new(vec![0.1, -0.2, 0.3, 0.4], [1, 4]), &device);
        let posterior = model
            .observe(
                &model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap(),
                obs,
                Noise::Keyed {
                    key: super::super::noise::NoiseKey::new(0xfeed),
                    stream: super::super::noise::StreamId::new(1),
                },
            )
            .unwrap();
        let actions = Tensor::from_data(
            TensorData::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0], [1, 3, 2]),
            &device,
        );
        let actual = model
            .forecast_mean_field(&posterior, actions.clone())
            .unwrap();

        // Independent scorer path, with posterior assimilation and prior point forecasts explicit.
        let shape = model.shape();
        let [batch, horizon, action_dim] = actions.dims();
        let action0 = actions
            .clone()
            .slice([0..batch, 0..1, 0..action_dim])
            .squeeze_dim::<2>(1);
        let mut h = model.inner().gru.step(
            Tensor::cat(vec![posterior.z.clone(), action0], 1),
            posterior.h.clone(),
        );
        let mut obs_steps = Vec::new();
        let mut latent_steps = Vec::new();
        for step in 0..horizon {
            let logits = model.inner().prior.forward(h.clone()).reshape([
                batch,
                shape.groups,
                shape.classes,
            ]);
            let z = burn::tensor::activation::softmax(logits, 2)
                .reshape([batch, shape.groups * shape.classes]);
            obs_steps.push(
                model
                    .inner()
                    .decoder
                    .forward(Tensor::cat(vec![h.clone(), z.clone()], 1))
                    .reshape([batch, 1, shape.obs]),
            );
            latent_steps.push(z.clone().reshape([batch, 1, shape.groups * shape.classes]));
            if step + 1 < horizon {
                let action = actions
                    .clone()
                    .slice([0..batch, step + 1..step + 2, 0..action_dim])
                    .squeeze_dim::<2>(1);
                h = model.inner().gru.step(Tensor::cat(vec![z, action], 1), h);
            }
        }
        assert_eq!(
            bits(actual.future_observations),
            bits(Tensor::cat(obs_steps, 1))
        );
        assert_eq!(
            bits(actual.future_latents),
            bits(Tensor::cat(latent_steps, 1))
        );
    }

    #[test]
    fn all_public_latent_paths_apply_unimix_bit_exactly() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: crate::config::Field::Set(8),
            groups: crate::config::Field::Set(2),
            classes: crate::config::Field::Set(3),
            feature: crate::config::Field::Set(8),
            unimix: crate::config::Field::Set(0.25),
            ..Default::default()
        }])
        .unwrap();
        let model = keyed_model(&config, &device, 0x25);
        let noise = Noise::Keyed {
            key: super::super::noise::NoiseKey::new(77),
            stream: super::super::noise::StreamId::new(3),
        };
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let observation =
            Tensor::from_data(TensorData::new(vec![0.1, -0.2, 0.3, 0.4], [1, 4]), &device);
        let feature = model.inner().encoder.forward(observation.clone());
        let post_logits = model
            .inner()
            .posterior
            .forward(Tensor::cat(vec![carry.h.clone(), feature], 1))
            .reshape([1, 2, 3]);
        let post_probs = crate::distributions::soft_latent_unimix(post_logits, 0.25)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let (key, stream) = match noise {
            Noise::Keyed { key, stream } => (key, stream),
            Noise::Compat => unreachable!(),
        };
        let expected_observe = sampled_onehot(
            &post_probs,
            1,
            2,
            3,
            (0..2).map(|lane| {
                key.uniform(
                    stream,
                    carry.step,
                    lane,
                    super::super::noise::NoisePurpose::Observe,
                )
            }),
        );
        let posterior = model.observe(&carry, observation, noise).unwrap();
        assert_eq!(bits(posterior.z.clone()), expected_observe);

        let actions = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device);
        let first_action = actions
            .clone()
            .slice([0..1, 0..1, 0..2])
            .squeeze_dim::<2>(1);
        let forecast_h = model.inner().gru.step(
            Tensor::cat(vec![posterior.z.clone(), first_action], 1),
            posterior.h.clone(),
        );
        let prior_logits = model.inner().prior.forward(forecast_h).reshape([1, 2, 3]);
        let expected_mean = crate::distributions::soft_latent_unimix(prior_logits.clone(), 0.25);
        let mean = model
            .forecast_mean_field(&posterior, actions.clone())
            .unwrap();
        assert_eq!(
            bits(mean.future_latents),
            bits(expected_mean.reshape([1, 1, 6]))
        );
        let prior_probs = crate::distributions::soft_latent_unimix(prior_logits, 0.25)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_sample = sampled_onehot(
            &prior_probs,
            1,
            2,
            3,
            (0..2).map(|lane| {
                key.uniform(
                    stream,
                    posterior.step + 1,
                    lane,
                    super::super::noise::NoisePurpose::Forecast,
                )
            }),
        );
        let sampled = model
            .forecast_sampled(&posterior, actions, NonZeroUsize::new(1).unwrap(), noise)
            .unwrap();
        assert_eq!(bits(sampled.future_latents), expected_sample);
    }

    #[test]
    fn zero_horizon_has_explicit_shape_error_for_both_forecasts() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = keyed_model(&config, &device, 0x0e);
        let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
        let posterior = model
            .observe(
                &carry,
                Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 4]), &device),
                Noise::Keyed {
                    key: super::super::noise::NoiseKey::new(0x0e),
                    stream: super::super::noise::StreamId::new(1),
                },
            )
            .unwrap();
        let actions = Tensor::from_data(TensorData::new(Vec::<f32>::new(), [3, 0, 5]), &device);
        for result in [
            model
                .forecast_mean_field(&posterior, actions.clone())
                .map(|_| ()),
            model
                .forecast_sampled(
                    &posterior,
                    actions,
                    NonZeroUsize::new(1).unwrap(),
                    Noise::Compat,
                )
                .map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(ModelError::Shape {
                    field: "forecast.actions",
                    expected,
                    actual,
                }) if expected == vec![1, 1, 2] && actual == vec![3, 0, 5]
            ));
        }
    }

    fn sampled_onehot(
        probs: &[f32],
        batch: usize,
        groups: usize,
        classes: usize,
        draws: impl Iterator<Item = f32>,
    ) -> Vec<u32> {
        let mut expected = vec![0.0f32; batch * groups * classes];
        for (lane, draw) in draws.enumerate() {
            let offset = lane * classes;
            let mut cumulative = 0.0;
            let mut selected = classes - 1;
            for class in 0..classes {
                cumulative += probs[offset + class];
                if draw < cumulative {
                    selected = class;
                    break;
                }
            }
            expected[offset + selected] = 1.0;
        }
        expected.into_iter().map(f32::to_bits).collect()
    }
}

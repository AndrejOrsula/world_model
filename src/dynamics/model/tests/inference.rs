use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};

use super::{keyed_model, keyed_noise};
use crate::config::{Field, Init};
use crate::data::BatchShape;
use crate::dynamics::config::ConfigInput;
use crate::dynamics::losses::Objective;
use crate::dynamics::model::Model;
use crate::dynamics::noise::{Noise, NoiseKey, StreamId};
use crate::error::ModelError;
use crate::internal::golden;
use crate::internal::test_rng::FlexRngGuard;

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
            model.forecast_sampled(&exhausted, one_step(), NonZeroUsize::new(1).unwrap(), noise),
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
                key: NoiseKey::new(55),
                stream: StreamId::new(3),
            },
        )
        .unwrap();
    let b = model
        .observe_features(
            &carry,
            encoded,
            Noise::Keyed {
                key: NoiseKey::new(55),
                stream: StreamId::new(3),
            },
        )
        .unwrap();
    assert_eq!(golden::bits(a.z), golden::bits(b.z));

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
        key: NoiseKey::new(56),
        stream: StreamId::new(4),
    };
    let built_in = model
        .losses(&batch, &Objective::default(), key_noise)
        .unwrap();
    let custom = model
        .losses_with_features(&batch, features, &Objective::default(), key_noise)
        .unwrap();
    assert_eq!(
        golden::bits(built_in.reconstruction),
        golden::bits(custom.reconstruction)
    );
    assert_eq!(golden::bits(built_in.kl), golden::bits(custom.kl));
}

#[test]
fn transition_outputs_equal_the_heads_used_by_sequence_losses() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        reward_bins: Field::Set(5),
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
                key: NoiseKey::new(83),
                stream: StreamId::new(2),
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
    assert_eq!(golden::bits(outputs.reward), golden::bits(expected.0));
    assert_eq!(
        golden::bits(outputs.continuation_logit),
        golden::bits(expected.1)
    );
}

#[test]
fn keyed_sampling_tracks_recurrent_time() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = keyed_model(&config, &device, 9);
    let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
    let noise = Noise::Keyed {
        key: NoiseKey::new(9),
        stream: StreamId::new(2),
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
        key: NoiseKey::new(91),
        stream: StreamId::new(8),
    };
    let first = model.observe(&carry, observation(), noise).unwrap();
    let second = twin.observe(&carry, observation(), noise).unwrap();
    assert_eq!(golden::bits(first.z.clone()), golden::bits(second.z));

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
    let _rng = FlexRngGuard::lock();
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
fn mean_field_observation_returns_unimixed_probabilities_and_uses_history() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: Field::Set(8),
        groups: Field::Set(2),
        classes: Field::Set(3),
        feature: Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let model = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(121)))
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
    assert_eq!(golden::bits(expected), golden::bits(mean_field.z.clone()));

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
    assert_eq!(
        golden::bits(history_expected),
        golden::bits(history_mean_field.z.clone())
    );
    assert_ne!(
        golden::bits(mean_field.z),
        golden::bits(history_mean_field.z)
    );
}

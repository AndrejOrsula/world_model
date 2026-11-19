use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};

use super::{keyed_model, keyed_noise};
use crate::config::Field;
use crate::data::BatchShape;
use crate::dynamics::config::ConfigInput;
use crate::dynamics::losses::Objective;
use crate::dynamics::noise::Noise;
use crate::error::ModelError;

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
        let wrong_context = Tensor::zeros([2, 3, config.feature_dim()], &device.clone().autodiff());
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
fn a_stale_carry_is_reported_before_the_observation_shape() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let first = keyed_model(&config, &device, 0x61);
    let second = keyed_model(&config, &device, 0x62);
    let carry = first.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
    let misshaped = Tensor::from_data(TensorData::new(vec![0.0; 3], [1, 3]), &device);
    assert!(matches!(
        second.observe(&carry, misshaped.clone(), Noise::Compat),
        Err(ModelError::StaleCarry)
    ));
    assert!(matches!(
        second.observe_mean_field(&carry, misshaped),
        Err(ModelError::StaleCarry)
    ));
}

#[test]
fn same_revision_with_different_semantic_config_is_rejected() {
    let device = Device::flex();
    let first_config = ConfigInput::resolve_layers(&[]).unwrap();
    let second_config = ConfigInput::resolve_layers(&[ConfigInput {
        unimix: Field::Set(0.25),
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
    posterior.binding.autodiff = false;
    let actions = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device);
    assert!(matches!(
        model.forecast_mean_field(&posterior, actions),
        Err(ModelError::DeviceMismatch)
    ));
}

#![cfg(feature = "flex")]

mod common;

use burn::tensor::{Device, Tensor, TensorData};
use world_model::config::{Field, ObservationPart, ResolutionEntry};
use world_model::data::{
    BatchShape, DeviceTransitionBatchInput, TransitionBatchInput, TransitionDataInput,
    TransitionMetadata, ValidatedBatch, ValidatedTransitionBatch,
};
use world_model::dynamics::{ConfigInput, Noise, NoiseKey, StreamId};
use world_model::error::{ConfigError, DataError};

#[test]
fn sparse_configuration_resolves_layers_and_checks_dimensions() {
    assert_eq!(
        world_model::dynamics::DYNAMICS_DEFAULTS_VERSION,
        "dynamics-defaults-v1"
    );
    let mut first = ConfigInput::default();
    first.hidden = Field::Set(64);
    let mut second = ConfigInput::default();
    second.hidden = Field::ResetDefault;
    second.obs_dim = Field::Set(3);
    let config = ConfigInput::resolve_layers(&[first, second]).unwrap();
    assert_eq!(config.hidden(), 128);
    assert_eq!(config.obs_dim(), 3);
    assert_eq!(
        config.resolution_report().origin("hidden"),
        Some(world_model::dynamics::ConfigOrigin::Layer(1))
    );
    assert_eq!(
        config.resolution_report().operation("hidden"),
        Some(world_model::dynamics::FieldOperation::ResetDefault)
    );
    assert_eq!(
        config.resolution_report().operation("obs_dim"),
        Some(world_model::dynamics::FieldOperation::Set)
    );
    assert_eq!(
        config.resolution_report().defaults_version(),
        world_model::dynamics::DYNAMICS_DEFAULTS_VERSION
    );
    let defaults = ConfigInput::resolve_layers(&[]).unwrap();
    assert_eq!(
        defaults.resolution_report().operation("hidden"),
        Some(world_model::dynamics::FieldOperation::Default)
    );
    assert_eq!(
        defaults.resolution_report().origin("hidden"),
        Some(world_model::dynamics::ConfigOrigin::Default)
    );

    let mut bad = ConfigInput::default();
    bad.groups = Field::Set(0);
    assert!(matches!(
        ConfigInput::resolve_layers(&[bad]),
        Err(ConfigError::Invalid {
            field: "groups",
            ..
        })
    ));
}

#[test]
fn model_forecast_carries_revision_and_stales_after_update() {
    // The unrelated backend draws below advance Flex's global RNG on purpose.
    let _rng = common::FlexRngGuard::lock();
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let mut model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(67)),
        )
        .unwrap();
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(2).unwrap())
        .unwrap();
    let obs = Tensor::from_data(
        TensorData::new(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [2, 4]),
        &device,
    );
    let posterior = model
        .observe(
            &carry,
            obs,
            Noise::Keyed {
                key: NoiseKey::new(7),
                stream: StreamId::new(11),
            },
        )
        .unwrap();
    let actions = Tensor::from_data(
        TensorData::new(vec![1., 0., 0., 1., 1., 0., 0., 1.], [2, 2, 2]),
        &device,
    );
    let forecast = model
        .forecast_mean_field(&posterior, actions.clone())
        .unwrap();
    assert_eq!(forecast.future_observations.dims(), [2, 2, 4]);
    let again = model
        .forecast_mean_field(&posterior, actions.clone())
        .unwrap();
    assert_eq!(
        common::bits(forecast.future_observations.clone()),
        common::bits(again.future_observations)
    );
    let sampled = model
        .forecast_sampled(
            &posterior,
            actions.clone(),
            std::num::NonZeroUsize::new(2).unwrap(),
            Noise::Keyed {
                key: NoiseKey::new(7),
                stream: StreamId::new(11),
            },
        )
        .unwrap();
    assert_eq!(sampled.future_observations.dims(), [2, 2, 2, 4]);
    let sampled_latents = common::bits(sampled.future_latents);
    let intervening = model
        .forecast_sampled(
            &posterior,
            actions.clone(),
            std::num::NonZeroUsize::new(2).unwrap(),
            Noise::Keyed {
                key: NoiseKey::new(99),
                stream: StreamId::new(3),
            },
        )
        .unwrap();
    let _unrelated_backend_draws = Tensor::<1>::random(
        [257],
        burn::tensor::Distribution::Uniform(0.0, 1.0),
        (&device, burn::tensor::DType::F32),
    );
    let repeated = model
        .forecast_sampled(
            &posterior,
            actions.clone(),
            std::num::NonZeroUsize::new(2).unwrap(),
            Noise::Keyed {
                key: NoiseKey::new(7),
                stream: StreamId::new(11),
            },
        )
        .unwrap();
    assert_eq!(
        common::bits(sampled.future_observations),
        common::bits(repeated.future_observations)
    );
    assert_eq!(sampled_latents, common::bits(repeated.future_latents));
    drop(intervening);
    let clone = model.clone();
    assert_eq!(model.revision(), clone.revision());
    model.mark_updated();
    assert!(matches!(
        model.forecast_mean_field(&posterior, actions),
        Err(world_model::error::ModelError::StaleCarry)
    ));
}

#[test]
fn mean_field_observe_is_deterministic_rng_free_and_history_conditioned() {
    const RNG_SEED: u64 = 0x91a7;
    // Two `Noise::Compat` observations from the same reseed of Flex's global RNG are compared.
    let _rng = common::FlexRngGuard::lock();
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(131)),
        )
        .unwrap();
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let observation =
        Tensor::from_data(TensorData::new(vec![0.1, -0.3, 0.2, 0.4], [1, 4]), &device);
    let features = model.encode(observation.clone()).unwrap();
    let built_in = model
        .observe_mean_field(&carry, observation.clone())
        .unwrap();
    let attached = model.observe_features_mean_field(&carry, features).unwrap();
    assert_eq!(
        common::bits(model.reconstruct(&built_in).unwrap()),
        common::bits(model.reconstruct(&attached).unwrap())
    );

    device.seed(RNG_SEED);
    let _ = model
        .observe_mean_field(&carry, observation.clone())
        .unwrap();
    let sampled_after_mean_field = model
        .observe(&carry, observation.clone(), Noise::Compat)
        .unwrap();
    device.seed(RNG_SEED);
    let sampled_without_mean_field = model
        .observe(&carry, observation.clone(), Noise::Compat)
        .unwrap();
    assert_eq!(
        common::bits(model.reconstruct(&sampled_after_mean_field).unwrap()),
        common::bits(model.reconstruct(&sampled_without_mean_field).unwrap())
    );

    let history_action = Tensor::from_data(TensorData::new(vec![0.7, -0.4], [1, 2]), &device);
    let history = model.advance(&built_in, history_action).unwrap();
    let after_history = model.observe_mean_field(&history, observation).unwrap();
    assert_ne!(
        common::bits(model.reconstruct(&built_in).unwrap()),
        common::bits(model.reconstruct(&after_history).unwrap())
    );
}

#[test]
fn validated_batch_rejects_wrong_shapes_and_nonfinite_values() {
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let good = TransitionBatchInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.0; 8],
        vec![0.0; 4],
        vec![0.0; 2],
        vec![1.0; 2],
        vec![1.0; 2],
    );
    let validated = config.validate_batch(good.clone()).unwrap();
    assert_eq!(validated.steps(), 2);
    assert_eq!(
        ValidatedBatch::try_from(good.clone()).unwrap().batch_size(),
        1
    );
    let bad = TransitionBatchInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.0; 7],
        vec![0.0; 4],
        vec![0.0; 2],
        vec![1.0; 2],
        vec![1.0; 2],
    );
    assert!(matches!(
        config.validate_batch(bad),
        Err(DataError::Shape {
            field: "observations",
            ..
        })
    ));
    let bad = TransitionBatchInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.0; 8],
        vec![0.0; 4],
        vec![0.0, f32::NAN],
        vec![1.0; 2],
        vec![1.0; 2],
    );
    assert!(matches!(
        config.validate_batch(bad),
        Err(DataError::NonFinite {
            field: "rewards",
            index: 1
        })
    ));
    // Continuation targets are binary, as `SequenceInputs` documents and the transition path
    // checks.
    for (continues, index) in [([1.0, 0.5], 1), ([2.0, 1.0], 0), ([1.0, -1.0], 1)] {
        let bad = TransitionBatchInput::new(
            BatchShape::new(1, 2, 4, 2),
            vec![0.0; 8],
            vec![0.0; 4],
            vec![0.0; 2],
            continues.to_vec(),
            vec![1.0; 2],
        );
        assert_eq!(
            ValidatedBatch::try_from(bad).err(),
            Some(DataError::InvalidValue {
                field: "continues",
                index
            }),
            "continues {continues:?}"
        );
    }
}

#[test]
fn device_batch_validation_awaits_readback_and_checks_values() {
    let device = Device::flex();
    let observations = vec![0.11, 0.12, 0.13, 0.21, 0.22, 0.23];
    let actions = vec![0.31, 0.32, 0.41, 0.42];
    let rewards = vec![5.1, 5.2];
    let continues = vec![1.0, 0.0];
    let mask = vec![1.0, 0.0];
    let valid = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(observations.clone(), [1, 2, 3]), &device),
        Tensor::from_data(TensorData::new(actions.clone(), [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(rewards.clone(), [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(continues.clone(), [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(mask.clone(), [1, 2]), &device),
    );
    let batch = common::block_on(ValidatedBatch::try_from_device(valid)).unwrap();
    assert_eq!(batch.batch_size(), 1);
    assert_eq!(batch.steps(), 2);
    assert_eq!(batch.observations(), observations);
    assert_eq!(batch.actions(), actions);
    assert_eq!(batch.rewards(), rewards);
    assert_eq!(batch.continues(), continues);
    assert_eq!(batch.mask(), mask);

    let invalid = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 8], [1, 2, 4]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 2], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 0.5], [1, 2]), &device),
    );
    assert!(matches!(
        common::block_on(ValidatedBatch::try_from_device(invalid)),
        Err(DataError::InvalidValue {
            field: "mask",
            index: 1,
        })
    ));

    let soft_continues = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 8], [1, 2, 4]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 2], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 0.7], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2]), &device),
    );
    assert!(matches!(
        common::block_on(ValidatedBatch::try_from_device(soft_continues)),
        Err(DataError::InvalidValue {
            field: "continues",
            index: 1,
        })
    ));

    let mismatch = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 8], [1, 2, 4]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 2], [1, 1, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.0; 2], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2]), &device),
    );
    assert!(matches!(
        common::block_on(ValidatedBatch::try_from_device(mismatch)),
        Err(DataError::Shape {
            field: "actions",
            ..
        })
    ));

    let zero_batch = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(Vec::<f32>::new(), [0, 2, 4]), &device),
        Tensor::from_data(TensorData::new(Vec::<f32>::new(), [0, 2, 2]), &device),
        Tensor::from_data(TensorData::new(Vec::<f32>::new(), [0, 2, 1]), &device),
        Tensor::from_data(TensorData::new(Vec::<f32>::new(), [0, 2, 1]), &device),
        Tensor::from_data(TensorData::new(Vec::<f32>::new(), [0, 2]), &device),
    );
    assert!(matches!(
        common::block_on(ValidatedBatch::try_from_device(zero_batch)),
        Err(DataError::Shape {
            field: "batch/steps",
            ..
        })
    ));
}

#[cfg(feature = "training")]
#[test]
fn fitter_rejects_a_batch_without_valid_rows_before_updating() {
    use world_model::dynamics::Fitter;
    let device = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let empty = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 1, 4, 2),
        vec![0.1, 0.2, 0.3, 0.4],
        vec![1.0, 0.0],
        vec![false],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    let mut fitter = Fitter::new_with_init(
        config,
        world_model::dynamics::Recipe::default(),
        &device,
        world_model::dynamics::Init::Keyed(NoiseKey::new(5)),
    )
    .unwrap();
    let revision = fitter.model().revision();
    let no_valid_rows = |result: Result<_, world_model::error::FitError>| {
        matches!(
            result,
            Err(world_model::error::FitError::Model(
                world_model::error::ModelError::InvalidInput("batch has no valid observation rows")
            ))
        )
    };
    assert!(no_valid_rows(fitter.step(&empty, Noise::Compat)));
    assert!(no_valid_rows(common::block_on(
        fitter.step_checked_async(&empty, Noise::Compat)
    )));
    assert_eq!(fitter.fit_steps(), 0);
    assert_eq!(fitter.model().revision(), revision);
}

#[cfg(feature = "training")]
#[test]
fn fitter_update_invalidates_existing_carries() {
    use world_model::dynamics::Fitter;
    let device = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let input = TransitionDataInput::new(
        BatchShape::new(1, 1, 4, 2),
        vec![0.1, 0.2, 0.3, 0.4],
        vec![1.0, 0.0],
        vec![true],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    let batch = ValidatedTransitionBatch::try_from(input).unwrap();
    let recipe = world_model::dynamics::Recipe::default();
    let mut fitter = Fitter::new_with_init(
        config,
        recipe,
        &device,
        world_model::dynamics::Init::Keyed(NoiseKey::new(5)),
    )
    .unwrap();
    let noise = Noise::Keyed {
        key: NoiseKey::new(5),
        stream: StreamId::new(0),
    };
    let carry = fitter
        .model()
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let observation = Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device);
    assert!(
        fitter
            .model()
            .observe(&carry, observation.clone(), noise)
            .is_ok()
    );
    let outcome = fitter
        .step(
            &batch,
            Noise::Keyed {
                key: NoiseKey::new(7),
                stream: StreamId::new(1),
            },
        )
        .unwrap();
    assert_ne!(carry.revision(), outcome.revision);
    assert_eq!(outcome.revision, fitter.model().revision());
    let actions = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device);
    let posterior = fitter
        .model()
        .observe(&carry, observation, noise)
        .unwrap_err();
    assert!(matches!(
        posterior,
        world_model::error::ModelError::StaleCarry
    ));
    let fresh = fitter
        .model()
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let posterior = fitter
        .model()
        .observe(
            &fresh,
            Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
            noise,
        )
        .unwrap();
    let _ = fitter
        .model()
        .forecast_mean_field(&posterior, actions)
        .unwrap();
}

/// State 3, a 1×4×6 image, then state 2: 29 packed columns.
fn mixed_parts() -> Vec<ObservationPart> {
    vec![
        ObservationPart::State { dim: 3 },
        ObservationPart::Pixels {
            channels: 1,
            height: 4,
            width: 6,
        },
        ObservationPart::State { dim: 2 },
    ]
}

#[test]
fn mixed_encoder_config_is_validated_before_allocation() {
    let resolve = |obs_dim, parts: Vec<ObservationPart>| {
        let mut layer = ConfigInput::default();
        layer.obs_dim = Field::Set(obs_dim);
        layer.mixed = Field::Set(Some(parts));
        ConfigInput::resolve_layers(&[layer])
    };
    let state = |dim| ObservationPart::State { dim };
    let pixels = |channels, height, width| ObservationPart::Pixels {
        channels,
        height,
        width,
    };
    for (obs_dim, parts) in [
        (4, vec![]),
        (4, vec![state(0), state(4)]),
        (4, vec![pixels(1, 4, 0)]),
        (5, vec![state(2), pixels(1, 1, 2)]),
        (3, vec![state(2), pixels(1, 1, 2)]),
    ] {
        assert!(
            matches!(
                resolve(obs_dim, parts.clone()),
                Err(ConfigError::Invalid { field: "mixed", .. })
            ),
            "{parts:?}"
        );
    }
    assert!(matches!(
        resolve(4, vec![pixels(2, usize::MAX, 1)]),
        Err(ConfigError::DimensionOverflow { field: "mixed" })
    ));
    // The mixed encoder counts toward the 256 Mi-parameter resolution ceiling. Ten thousand
    // one-wide state parts at the default 128-wide feature need about 331 M encoder and fuse
    // weights, while a vector encoder over the same 10,000 columns resolves.
    assert!(matches!(
        resolve(10_000, vec![state(1); 10_000]),
        Err(ConfigError::DimensionOverflow {
            field: "model_parameters"
        })
    ));
    let mut vector = ConfigInput::default();
    vector.obs_dim = Field::Set(10_000);
    assert!(ConfigInput::resolve_layers(&[vector]).is_ok());
    let mut both = ConfigInput::default();
    both.pixel = Field::Set(Some((1, 2, 2)));
    both.mixed = Field::Set(Some(vec![state(4)]));
    assert!(matches!(
        ConfigInput::resolve_layers(&[both]),
        Err(ConfigError::Invalid {
            field: "mixed",
            reason: "cannot be combined with pixel"
        })
    ));

    // `mixed` is optional: it resets and clears to `None`, recording the layer.
    let mut layer = ConfigInput::default();
    layer.obs_dim = Field::Set(29);
    layer.mixed = Field::Set(Some(mixed_parts()));
    let config = ConfigInput::resolve_layers(std::slice::from_ref(&layer)).unwrap();
    assert_eq!(config.mixed(), Some(mixed_parts().as_slice()));
    let mut clear = ConfigInput::default();
    clear.mixed = Field::Clear;
    let cleared = ConfigInput::resolve_layers(&[layer, clear]).unwrap();
    assert_eq!(cleared.mixed(), None);
    assert_eq!(
        cleared.resolution_report().origin("mixed"),
        Some(world_model::dynamics::ConfigOrigin::Layer(1))
    );
}

#[test]
fn mixed_encoder_models_build_with_both_initializers_and_train() {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.obs_dim = Field::Set(29);
    layer.mixed = Field::Set(Some(mixed_parts()));
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();
    let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 29, 2),
        (0..58).map(|i| i as f32 / 58.0).collect(),
        vec![0.2, -0.1, -0.3, 0.4],
        vec![true, true],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    let noise = Noise::Keyed {
        key: NoiseKey::new(93),
        stream: StreamId::new(1),
    };
    for init in [
        world_model::dynamics::Init::Compat,
        world_model::dynamics::Init::Keyed(NoiseKey::new(94)),
    ] {
        let model = config.build_model_with_init(&device, init).unwrap();
        let losses = model
            .losses_transitions(&batch, &world_model::dynamics::Objective::default(), noise)
            .unwrap();
        for loss in [losses.reconstruction, losses.kl] {
            let loss = common::bits(loss);
            assert_eq!(loss.len(), 1);
            assert!(f32::from_bits(loss[0]).is_finite());
        }
        let carry = model
            .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
            .unwrap();
        let posterior = model
            .observe(
                &carry,
                Tensor::from_data(TensorData::new(vec![0.5; 29], [1, 29]), &device),
                noise,
            )
            .unwrap();
        let forecast = model
            .forecast_mean_field(&posterior, Tensor::zeros([1, 3, 2], &device))
            .unwrap();
        assert_eq!(forecast.future_observations.dims(), [1, 3, 29]);
    }
}

#[test]
fn strict_dynamics_losses_use_validated_transition_rows() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(91)),
        )
        .unwrap();
    let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, config.obs_dim(), config.action_dim()),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![0.2, -0.1, -0.3, 0.4],
        vec![true, true],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::new(None, None, None, None),
    ))
    .unwrap();
    let losses = model
        .losses_transitions(
            &batch,
            &world_model::dynamics::Objective::default(),
            Noise::Keyed {
                key: NoiseKey::new(92),
                stream: StreamId::new(1),
            },
        )
        .unwrap();
    assert_eq!(losses.reconstruction.dims(), [1]);
    assert_eq!(losses.kl.dims(), [1]);

    let empty = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, config.obs_dim(), config.action_dim()),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![0.2, -0.1, -0.3, 0.4],
        vec![false, false],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    let no_valid_rows = Some(world_model::error::ModelError::InvalidInput(
        "transition batch contains no valid rows",
    ));
    assert_eq!(
        model
            .losses_transitions(
                &empty,
                &world_model::dynamics::Objective::default(),
                Noise::Compat
            )
            .err(),
        no_valid_rows
    );
    assert_eq!(
        model
            .losses_transitions_with_features(
                &empty,
                Tensor::zeros([1, 2, config.feature_dim()], &device),
                &world_model::dynamics::Objective::default(),
                Noise::Compat
            )
            .err(),
        no_valid_rows
    );
}

#[test]
fn initial_carry_rejects_an_unaddressable_state() {
    let device = Device::flex();
    let model = ConfigInput::resolve_layers(&[])
        .unwrap()
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(3)),
        )
        .unwrap();
    let batch = std::num::NonZeroUsize::new(usize::MAX).unwrap();
    assert_eq!(
        model.initial_carry(batch).err(),
        Some(world_model::error::ModelError::InvalidInput(
            "carry state size overflow"
        ))
    );
}

#[test]
fn strict_dynamics_masks_extreme_padding_and_honors_reset_boundaries() {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(1);
    layer.classes = Field::Set(1);
    layer.feature = Field::Set(8);
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(113)),
        )
        .unwrap();
    let noise = Noise::Keyed {
        key: NoiseKey::new(114),
        stream: StreamId::new(1),
    };
    let make_batch = |observations: Vec<f32>,
                      actions: Vec<f32>,
                      valid: Vec<bool>,
                      shape: BatchShape,
                      metadata: TransitionMetadata| {
        ValidatedTransitionBatch::try_from(TransitionDataInput::new(
            shape,
            observations,
            actions,
            valid,
            Some(config.action_schema().clone()),
            None,
            None,
            None,
            None,
            metadata,
        ))
        .unwrap()
    };

    let padded_shape = BatchShape::new(1, 2, config.obs_dim(), config.action_dim());
    let common_obs = vec![0.1, -0.2, 0.3, -0.4];
    let common_actions = vec![0.2, -0.1];
    let zeros_padded = make_batch(
        [common_obs.clone(), vec![0.0; 4]].concat(),
        [common_actions.clone(), vec![0.0; 2]].concat(),
        vec![true, false],
        padded_shape,
        TransitionMetadata::default(),
    );
    let extreme_padded = make_batch(
        [common_obs, vec![f32::MAX; 4]].concat(),
        [common_actions, vec![f32::MAX; 2]].concat(),
        vec![true, false],
        padded_shape,
        TransitionMetadata::default(),
    );
    let zero_losses = model
        .losses_transitions(
            &zeros_padded,
            &world_model::dynamics::Objective::default(),
            noise,
        )
        .unwrap();
    let extreme_losses = model
        .losses_transitions(
            &extreme_padded,
            &world_model::dynamics::Objective::default(),
            noise,
        )
        .unwrap();
    assert_eq!(
        tensor_values(zero_losses.reconstruction),
        tensor_values(extreme_losses.reconstruction)
    );
    assert_eq!(
        tensor_values(zero_losses.kl),
        tensor_values(extreme_losses.kl)
    );
    let features_zero = Tensor::from_data(
        TensorData::new(
            vec![0.1; config.feature_dim()]
                .into_iter()
                .chain(vec![0.0; config.feature_dim()])
                .collect(),
            [1, 2, config.feature_dim()],
        ),
        &device,
    );
    let features_extreme = Tensor::from_data(
        TensorData::new(
            vec![0.1; config.feature_dim()]
                .into_iter()
                .chain(vec![f32::MAX; config.feature_dim()])
                .collect(),
            [1, 2, config.feature_dim()],
        ),
        &device,
    );
    let zero_feature_losses = model
        .losses_transitions_with_features(
            &zeros_padded,
            features_zero,
            &world_model::dynamics::Objective::default(),
            noise,
        )
        .unwrap();
    let extreme_feature_losses = model
        .losses_transitions_with_features(
            &zeros_padded,
            features_extreme,
            &world_model::dynamics::Objective::default(),
            noise,
        )
        .unwrap();
    assert_eq!(
        tensor_values(zero_feature_losses.reconstruction),
        tensor_values(extreme_feature_losses.reconstruction)
    );
    assert_eq!(
        tensor_values(zero_feature_losses.kl),
        tensor_values(extreme_feature_losses.kl)
    );

    let obs_a = vec![0.1, 0.2, -0.1, -0.2];
    let obs_b = vec![-0.3, 0.4, 0.2, -0.1];
    let combined = make_batch(
        [obs_a.clone(), obs_b.clone()].concat(),
        vec![0.0; 4],
        vec![true, true],
        BatchShape::new(1, 2, config.obs_dim(), config.action_dim()),
        TransitionMetadata::new(
            Some(vec![true, false]),
            Some(vec![false, false]),
            Some(vec![false, true]),
            None,
        ),
    );
    let independent = |observation: Vec<f32>, reset| {
        make_batch(
            observation,
            vec![0.0; config.action_dim()],
            vec![true],
            BatchShape::new(1, 1, config.obs_dim(), config.action_dim()),
            TransitionMetadata::new(
                Some(vec![false]),
                Some(vec![false]),
                Some(vec![reset]),
                None,
            ),
        )
    };
    let independent_a = independent(obs_a, false);
    let independent_b = independent(obs_b, true);
    let objective = world_model::dynamics::Objective::default();
    let combined_losses = model
        .losses_transitions(&combined, &objective, noise)
        .unwrap();
    let a_losses = model
        .losses_transitions(&independent_a, &objective, noise)
        .unwrap();
    let b_losses = model
        .losses_transitions(&independent_b, &objective, noise)
        .unwrap();
    let expected_reconstruction = (a_losses.reconstruction + b_losses.reconstruction) * 0.5;
    let expected_kl = (a_losses.kl + b_losses.kl) * 0.5;
    assert!(
        (tensor_values(combined_losses.reconstruction)[0]
            - tensor_values(expected_reconstruction)[0])
            .abs()
            < 1e-5
    );
    assert!((tensor_values(combined_losses.kl)[0] - tensor_values(expected_kl)[0]).abs() < 1e-5);
}

#[test]
fn transition_feature_losses_ignore_nonfinite_padding_and_preserve_valid_gradients() {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(1);
    layer.classes = Field::Set(1);
    layer.feature = Field::Set(8);
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(115)),
        )
        .unwrap();
    let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, config.obs_dim(), config.action_dim()),
        vec![0.1, -0.2, 0.3, -0.4, 0.0, 0.0, 0.0, 0.0],
        vec![0.2, -0.1, 0.0, 0.0],
        vec![true, false],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    let valid_features = vec![0.1; config.feature_dim()];
    let noise = Noise::Keyed {
        key: NoiseKey::new(116),
        stream: StreamId::new(1),
    };
    let losses = |padding: Vec<f32>| {
        let features = Tensor::from_data(
            TensorData::new(
                [valid_features.clone(), padding].concat(),
                [1, 2, config.feature_dim()],
            ),
            &device,
        );
        model
            .losses_transitions_with_features(
                &batch,
                features,
                &world_model::dynamics::Objective::default(),
                noise,
            )
            .unwrap()
    };
    let zero_losses = losses(vec![0.0; config.feature_dim()]);
    for padding in [
        vec![f32::NAN; config.feature_dim()],
        vec![f32::INFINITY; config.feature_dim()],
        vec![f32::NEG_INFINITY; config.feature_dim()],
    ] {
        let nonfinite_losses = losses(padding);
        assert_eq!(
            tensor_values(zero_losses.reconstruction.clone()),
            tensor_values(nonfinite_losses.reconstruction)
        );
        assert_eq!(
            tensor_values(zero_losses.kl.clone()),
            tensor_values(nonfinite_losses.kl)
        );
    }

    #[cfg(feature = "training")]
    {
        let autodiff_device = Device::flex().autodiff();
        let autodiff_model = config
            .build_model_with_init(
                &autodiff_device,
                world_model::dynamics::Init::Keyed(NoiseKey::new(115)),
            )
            .unwrap();
        let feature_gradients = |padding: Vec<f32>| {
            let features = Tensor::from_data(
                TensorData::new(
                    [valid_features.clone(), padding].concat(),
                    [1, 2, config.feature_dim()],
                ),
                &autodiff_device,
            )
            .require_grad();
            let losses = autodiff_model
                .losses_transitions_with_features(
                    &batch,
                    features.clone(),
                    &world_model::dynamics::Objective::default(),
                    noise,
                )
                .unwrap();
            let gradients = (losses.reconstruction.sum() + losses.kl.sum()).backward();
            features
                .grad(&gradients)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        let zero_gradients = feature_gradients(vec![0.0; config.feature_dim()]);
        for padding in [
            vec![f32::NAN; config.feature_dim()],
            vec![f32::INFINITY; config.feature_dim()],
            vec![f32::NEG_INFINITY; config.feature_dim()],
        ] {
            let gradients = feature_gradients(padding);
            assert_eq!(
                &gradients[..config.feature_dim()],
                &zero_gradients[..config.feature_dim()]
            );
            assert!(
                gradients[config.feature_dim()..]
                    .iter()
                    .all(|gradient| *gradient == 0.0)
            );
        }
    }
}

#[test]
fn forecast_limits_reject_horizon_before_rollout() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(101)),
        )
        .unwrap();
    assert!(matches!(
        model.initial_carry_with_limit(std::num::NonZeroUsize::new(1).unwrap(), 1),
        Err(world_model::error::ModelError::Limit {
            what: "carry state bytes"
        })
    ));
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let observation = Tensor::zeros([1, config.obs_dim()], &device);
    let noise = Noise::Keyed {
        key: NoiseKey::new(101),
        stream: StreamId::new(0),
    };
    let posterior = model.observe(&carry, observation, noise).unwrap();
    let actions = Tensor::zeros([1, 2, config.action_dim()], &device);
    let limits = world_model::dynamics::ForecastLimits::new(1, 1, 1024).unwrap();
    assert!(matches!(
        model.forecast_mean_field_with_limits(&posterior, actions, limits),
        Err(world_model::error::ModelError::Limit {
            what: "forecast steps"
        })
    ));
}

/// Lanes, particles and horizon of the exact-limit sampled forecast.
const LIMIT_LANES: usize = 2;
const LIMIT_PARTICLES: usize = 3;
const LIMIT_HORIZON: usize = 4;

/// A keyed sampled forecast of `LIMIT_LANES` lanes, `LIMIT_PARTICLES` particles and
/// `LIMIT_HORIZON` steps, and the output bytes it needs: both output tensors, `f32` each. The
/// closure runs it under `ForecastLimits::new(max_steps, LIMIT_PARTICLES, max_output_bytes)`.
fn limited_sampled_forecast() -> (
    usize,
    impl Fn(
        usize,
        usize,
    ) -> Result<world_model::dynamics::SampledForecast, world_model::error::ModelError>,
) {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let config =
        ConfigInput::resolve_layers(&[layer]).expect("the limit configuration should resolve");
    let model = config
        .build_model_with_init(
            &device,
            world_model::dynamics::Init::Keyed(NoiseKey::new(151)),
        )
        .expect("the limit configuration should build a keyed model");
    let noise = Noise::Keyed {
        key: NoiseKey::new(152),
        stream: StreamId::new(1),
    };
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(LIMIT_LANES).expect("lanes are nonzero"))
        .expect("the initial carry should build");
    let observation = Tensor::from_data(
        TensorData::new(
            (0..LIMIT_LANES * config.obs_dim())
                .map(|index| index as f32 / 10.0)
                .collect::<Vec<f32>>(),
            [LIMIT_LANES, config.obs_dim()],
        ),
        &device,
    );
    let posterior = model
        .observe(&carry, observation, noise)
        .expect("a matching observation should be accepted");
    let actions = Tensor::<3>::from_data(
        TensorData::new(
            (0..LIMIT_LANES * LIMIT_HORIZON)
                .flat_map(|row| {
                    let mut one_hot = vec![0.0f32; config.action_dim()];
                    one_hot[row % config.action_dim()] = 1.0;
                    one_hot
                })
                .collect::<Vec<f32>>(),
            [LIMIT_LANES, LIMIT_HORIZON, config.action_dim()],
        ),
        &device,
    );
    let output_bytes = LIMIT_LANES
        * LIMIT_PARTICLES
        * LIMIT_HORIZON
        * (config.obs_dim() + config.latent_dim())
        * size_of::<f32>();
    let forecast = move |max_steps, max_output_bytes| {
        model.forecast_sampled_with_limits(
            &posterior,
            actions.clone(),
            std::num::NonZeroUsize::new(LIMIT_PARTICLES).expect("particles are nonzero"),
            noise,
            world_model::dynamics::ForecastLimits::new(
                max_steps,
                LIMIT_PARTICLES,
                max_output_bytes,
            )
            .expect("nonzero forecast limits should be valid"),
        )
    };
    (output_bytes, forecast)
}

/// A sampled forecast whose step limit equals its horizon runs, and gives the forecast that
/// a limit with headroom gives; one step lower is `ModelError::Limit`.
#[test]
fn sampled_forecast_admits_exactly_its_step_limit() {
    let (output_bytes, forecast) = limited_sampled_forecast();
    let exact = forecast(LIMIT_HORIZON, output_bytes).unwrap();
    let roomy = forecast(usize::MAX, isize::MAX as usize).unwrap();
    assert_eq!(exact.future_observations.dims()[2], LIMIT_HORIZON);
    assert_eq!(
        common::bits(exact.future_observations),
        common::bits(roomy.future_observations)
    );
    assert_eq!(
        common::bits(exact.future_latents),
        common::bits(roomy.future_latents)
    );
    assert!(matches!(
        forecast(LIMIT_HORIZON - 1, output_bytes),
        Err(world_model::error::ModelError::Limit {
            what: "forecast steps"
        })
    ));
}

/// A sampled forecast whose output-byte limit equals the bytes of both output tensors runs;
/// one byte lower is `ModelError::Limit`.
#[test]
fn sampled_forecast_admits_exactly_its_output_byte_limit() {
    let (output_bytes, forecast) = limited_sampled_forecast();
    let exact = forecast(LIMIT_HORIZON, output_bytes).unwrap();
    let allocated: usize = [
        exact.future_observations.dims().as_slice(),
        exact.future_latents.dims().as_slice(),
    ]
    .iter()
    .map(|dims| dims.iter().product::<usize>() * size_of::<f32>())
    .sum();
    assert_eq!(
        allocated, output_bytes,
        "the limit counts both output tensors"
    );
    assert!(matches!(
        forecast(LIMIT_HORIZON, output_bytes - 1),
        Err(world_model::error::ModelError::Limit {
            what: "forecast output bytes"
        })
    ));
}

#[cfg(feature = "training")]
#[test]
fn module_device_moves_are_derived_from_parameters_and_check_autodiff() {
    use burn::module::Module;
    let auto = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = config
        .build_model_with_init(&auto, world_model::dynamics::Init::Keyed(NoiseKey::new(11)))
        .unwrap();
    let auto_carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    assert!(auto_carry.is_autodiff());
    let inference = model.clone().to_device(&Device::flex());
    let observation = Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &auto);
    let result = inference.observe(
        &auto_carry,
        observation,
        Noise::Keyed {
            key: NoiseKey::new(11),
            stream: StreamId::new(0),
        },
    );
    assert!(
        result.is_ok(),
        "the moved module keeps its parameter autodiff context: {result:?}"
    );
    assert_eq!(
        inference
            .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
            .unwrap()
            .revision(),
        model.revision()
    );
}

#[test]
fn dynamics_layered_resolution_rules_and_provenance_are_the_shared_ones() {
    use world_model::config::{ConfigOrigin, FieldOperation};
    use world_model::data::ActionSchema;

    let report = ConfigInput::resolve_layers(&[])
        .unwrap()
        .resolution_report()
        .clone();
    assert_eq!(
        report
            .fields()
            .iter()
            .map(ResolutionEntry::field)
            .collect::<Vec<_>>(),
        [
            "hidden",
            "groups",
            "classes",
            "feature",
            "obs_dim",
            "n_actions",
            "pixel",
            "mixed",
            "unimix",
            "reward_bins",
            "reward_symlog_range",
            "action_schema"
        ]
    );
    assert!(
        report
            .fields()
            .iter()
            .all(|entry| entry.operation() == FieldOperation::Default
                && entry.origin() == ConfigOrigin::Default)
    );

    // `pixel` resets and clears to `None`, recording the operation and its layer.
    let mut pixel = ConfigInput::default();
    pixel.obs_dim = Field::Set(6);
    pixel.pixel = Field::Set(Some((1, 2, 3)));
    for (operation, recorded) in [
        (Field::ResetDefault, FieldOperation::ResetDefault),
        (Field::Clear, FieldOperation::Clear),
    ] {
        let mut upper = ConfigInput::default();
        upper.pixel = operation;
        let config = ConfigInput::resolve_layers(&[pixel.clone(), upper]).unwrap();
        assert_eq!(
            config.resolution_report().operation("pixel"),
            Some(recorded)
        );
        assert_eq!(
            config.resolution_report().origin("pixel"),
            Some(ConfigOrigin::Layer(1))
        );
    }

    // An explicit schema resets to the derived identity schema; clearing it is rejected.
    let mut schema = ConfigInput::default();
    schema.action_schema = Field::Set(ActionSchema::DiscreteOneHot { cardinality: 2 });
    let mut reset = ConfigInput::default();
    reset.action_schema = Field::ResetDefault;
    let config = ConfigInput::resolve_layers(&[schema.clone(), reset]).unwrap();
    assert!(matches!(
        config.action_schema(),
        ActionSchema::Continuous { .. }
    ));
    assert_eq!(
        config.resolution_report().operation("action_schema"),
        Some(FieldOperation::ResetDefault)
    );
    let mut clear = ConfigInput::default();
    clear.action_schema = Field::Clear;
    assert!(matches!(
        ConfigInput::resolve_layers(&[schema, clear]),
        Err(ConfigError::ClearRequired {
            field: "action_schema"
        })
    ));

    // Field order decides which rejected operation is reported, not layer order.
    let mut early = ConfigInput::default();
    early.classes = Field::Clear;
    let mut late = ConfigInput::default();
    late.hidden = Field::Clear;
    assert!(matches!(
        ConfigInput::resolve_layers(&[early, late]),
        Err(ConfigError::ClearRequired { field: "hidden" })
    ));
}

fn tensor_values(tensor: Tensor<1>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data should convert to f32")
}

#[test]
fn device_validity_readback_counts_four_bytes_per_row() {
    use world_model::data::{DataLimits, DeviceTransitionDataInput};
    let device = Device::flex();
    let input = || {
        DeviceTransitionDataInput::new(
            Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
            Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2, 1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0; 2], [1, 2]), &device),
            Some(world_model::data::ActionSchema::DiscreteOneHot { cardinality: 1 }),
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        )
    };
    // Six data floats plus two validity floats: 32 bytes at readback, 26 on the host.
    let limits = DataLimits::default().with_max_bytes(32);
    let exact = common::block_on(ValidatedTransitionBatch::try_from_device_with_limits(
        input(),
        limits,
    ));
    assert!(exact.is_ok(), "exact readback boundary failed: {exact:?}");
    let result = common::block_on(ValidatedTransitionBatch::try_from_device_with_limits(
        input(),
        limits.with_max_bytes(31),
    ));
    assert!(
        matches!(result, Err(DataError::Limit { .. })),
        "device readback exceeding max_bytes was accepted: {result:?}"
    );
}

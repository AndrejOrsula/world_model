#![cfg(all(
    feature = "wgpu",
    feature = "training",
    feature = "checkpoint",
    not(target_family = "wasm")
))]

use burn::backend::wgpu::graphics::AutoGraphicsApi;
use burn::backend::wgpu::{RuntimeOptions, WgpuDevice, try_init_setup};
use burn::tensor::{DType, Device, Tensor, TensorData};
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{ConfigInput as DynamicsConfigInput, Init as DynamicsInit, NoiseKey};

fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    burn::tensor::try_read_sync(tensor.into_data_async())
        .expect("synchronous WGPU readback is supported")
        .expect("WGPU tensor readback")
        .try_to_vec::<f32>()
        .expect("F32 tensor contents")
}

fn assert_finite_and_nonzero(values: &[f32], label: &str) {
    assert!(!values.is_empty(), "{label} must have elements");
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{label} contains a non-finite value: {values:?}"
    );
    assert!(
        values.iter().any(|value| value.abs() > 1.0e-8),
        "{label} is entirely zero: {values:?}"
    );
}

fn assert_same_bits(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label} shape length");
    assert!(
        left.iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "{label} changed across same-device checkpoint restore"
    );
}

fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn mixed_lane_reset_controls(
    dynamics_config: &world_model::dynamics::ResolvedConfig,
    dynamics: &world_model::dynamics::Model,
    device: &Device,
) {
    let reset_observation = vec![0.4, -0.2, 0.1, 0.7];
    let prior_observation = vec![-0.5, 0.6, -0.3, 0.2];
    let features = vec![
        0.2, -0.3, 0.1, 0.7, -0.4, 0.6, 0.9, -0.2, -0.1, 0.5, -0.7, 0.3, 0.8, -0.6, 0.4, 0.1, -0.5,
        0.2, 0.6, -0.3, 0.7, -0.8, 0.1, 0.4, 0.3, 0.9, -0.2, 0.5, -0.6, 0.1, 0.8, -0.4,
    ];
    let observations = [
        reset_observation.clone(),
        reset_observation.clone(),
        prior_observation,
        reset_observation,
    ]
    .concat();
    let actions = vec![0.8, -0.6, 0.3, 0.9, 0.8, -0.6, 0.3, 0.9];
    let make_reset_batch = |observations: Vec<f32>, reset_before_current: Vec<bool>| {
        ValidatedTransitionBatch::try_from(TransitionDataInput::new(
            BatchShape::new(
                2,
                2,
                dynamics_config.obs_dim(),
                dynamics_config.action_dim(),
            ),
            observations,
            actions.clone(),
            vec![true; 4],
            Some(dynamics_config.action_schema().clone()),
            None,
            None,
            None,
            None,
            TransitionMetadata::new(
                Some(vec![false; 4]),
                Some(vec![false; 4]),
                Some(reset_before_current),
                None,
            ),
        ))
        .expect("valid two-lane dynamics model reset batch")
    };
    let mixed_reset = make_reset_batch(observations.clone(), vec![false, true, false, false]);
    let unchanged_control = make_reset_batch(observations.clone(), vec![false; 4]);
    let all_reset_control = make_reset_batch(observations, vec![true; 4]);
    let reset_noise = world_model::dynamics::Noise::Keyed {
        key: NoiseKey::new(12),
        stream: world_model::dynamics::StreamId::new(4),
    };
    let objective = world_model::dynamics::Objective::default();
    let run_control = |batch: &ValidatedTransitionBatch, label: &str| {
        let attached_features = tensor(features.clone(), [2, 2, 8], device).require_grad();
        let losses = dynamics
            .losses_transitions_with_features(
                batch,
                attached_features.clone(),
                &objective,
                reset_noise,
            )
            .unwrap_or_else(|error| panic!("{label} dynamics model reset losses: {error}"));
        assert_eq!(losses.reconstruction.dims(), [1], "{label} reconstruction");
        assert_eq!(losses.kl.dims(), [1], "{label} KL");
        let reconstruction = read_f32(losses.reconstruction.clone());
        let kl = read_f32(losses.kl.clone());
        assert!(
            reconstruction[0].is_finite(),
            "{label} reconstruction finite"
        );
        assert!(kl[0].is_finite(), "{label} KL finite");
        let total = losses.reconstruction + losses.kl.mul_scalar(objective.kl_scale() as f32);
        let gradients = total.backward();
        let feature_gradient = attached_features
            .grad(&gradients)
            .unwrap_or_else(|| panic!("{label} attached feature gradient"));
        assert_eq!(
            feature_gradient.dims(),
            [2, 2, 8],
            "{label} feature gradient"
        );
        assert_eq!(
            feature_gradient.dtype(),
            DType::F32,
            "{label} feature gradient dtype"
        );
        let feature_gradient = read_f32(feature_gradient);
        assert_eq!(feature_gradient.len(), 32, "{label} feature gradient count");
        assert!(
            feature_gradient.iter().all(|value| value.is_finite()),
            "{label} feature gradient contains non-finite values: {feature_gradient:?}"
        );
        for lane in 0..2 {
            let range = lane * 16..(lane + 1) * 16;
            assert!(
                feature_gradient[range].iter().any(|value| *value != 0.0),
                "{label} lane {lane} feature gradient is zero"
            );
        }
        (reconstruction, kl, feature_gradient)
    };
    let (mixed_reconstruction, mixed_kl, mixed_gradient) = run_control(&mixed_reset, "mixed reset");
    let (unchanged_reconstruction, unchanged_kl, unchanged_gradient) =
        run_control(&unchanged_control, "no reset");
    let (all_reset_reconstruction, all_reset_kl, all_reset_gradient) =
        run_control(&all_reset_control, "all reset");
    assert_eq!(mixed_reconstruction.len(), 1);
    assert_eq!(mixed_kl.len(), 1);
    assert_eq!(unchanged_reconstruction.len(), 1);
    assert_eq!(unchanged_kl.len(), 1);
    assert_eq!(all_reset_reconstruction.len(), 1);
    assert_eq!(all_reset_kl.len(), 1);

    let same_lane = |left: &[f32], right: &[f32], index: usize| {
        let start = index * 16;
        let end = start + 16;
        left[start..end]
            .iter()
            .zip(&right[start..end])
            .all(|(left, right)| left.to_bits() == right.to_bits())
    };
    assert!(
        same_lane(&mixed_gradient, &all_reset_gradient, 0),
        "reset lane feature gradient matches all-reset control"
    );
    assert!(
        same_lane(&mixed_gradient, &unchanged_gradient, 1),
        "retained lane feature gradient matches no-reset control"
    );
    assert!(
        !same_lane(&mixed_gradient, &unchanged_gradient, 0),
        "reset must change lane 0 feature gradient versus no-reset control"
    );
    assert!(
        !same_lane(&mixed_gradient, &all_reset_gradient, 1),
        "mixed mask must retain lane 1 versus all-reset control"
    );
    eprintln!("dynamics model mixed-lane reset gradient controls passed");
}

#[cfg(feature = "flex")]
#[test]
fn flex_mixed_lane_reset_controls_match_per_lane_gradients() {
    let device = Device::flex().autodiff();
    let mut layer = DynamicsConfigInput::new(4, 2);
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let dynamics_config =
        DynamicsConfigInput::resolve_layers(&[layer]).expect("valid small dynamics model config");
    let dynamics = dynamics_config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(11)))
        .unwrap();
    mixed_lane_reset_controls(&dynamics_config, &dynamics, &device);
}

#[test]
#[ignore = "requires a real discrete WGPU adapter; run explicitly on a qualified host"]
fn discrete_wgpu_predictor_checkpoint_and_gradient_smoke() {
    // The guard sets CUBECL_WGPU_DEFAULT_DEVICE=DiscreteGpu(0); this setup path honors it.
    let selector = WgpuDevice::default();
    let setup = try_init_setup::<AutoGraphicsApi>(&selector, RuntimeOptions::default())
        .expect("initialize discrete WGPU adapter");
    let info = setup.adapter.get_info();
    assert_eq!(format!("{:?}", info.device_type), "DiscreteGpu");
    let adapter = serde_json::json!({
        "name": info.name,
        "backend": format!("{:?}", info.backend),
        "device_type": format!("{:?}", info.device_type),
        "vendor": info.vendor,
        "device": info.device,
        "driver": info.driver,
        "driver_info": info.driver_info,
    });
    println!("WORLD_MODEL_WGPU_ADAPTER {adapter}");
    let device = Device::wgpu_options()
        .setup(setup)
        .init()
        .expect("register selected discrete WGPU adapter with Burn");

    let mut layer = DynamicsConfigInput::new(4, 2);
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let dynamics_config =
        DynamicsConfigInput::resolve_layers(&[layer]).expect("valid small dynamics model config");
    let dynamics = dynamics_config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(11)))
        .unwrap();
    let observation = tensor(vec![0.2, -0.1, 0.4, 0.3], [1, 4], &device);
    assert_eq!(observation.dtype(), DType::F32);
    let posterior = dynamics
        .observe_mean_field(
            &dynamics
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            observation,
        )
        .expect("dynamics model observation on WGPU");
    let actions = tensor(vec![0.8, 0.2, 0.1, 0.9, 0.7, 0.3], [1, 3, 2], &device);
    let forecast = dynamics
        .forecast_mean_field(&posterior, actions)
        .expect("dynamics model action-conditioned forecast on WGPU");
    assert_eq!(forecast.future_observations.dims(), [1, 3, 4]);
    assert_eq!(forecast.future_observations.dtype(), DType::F32);
    assert_eq!(forecast.future_latents.dtype(), DType::F32);
    let forecast_observations = read_f32(forecast.future_observations);
    let forecast_latents = read_f32(forecast.future_latents);
    assert_finite_and_nonzero(
        &forecast_observations,
        "dynamics model forecast observations",
    );
    assert_finite_and_nonzero(&forecast_latents, "dynamics model forecast latents");

    let checkpoint = dynamics
        .save_checkpoint()
        .expect("save WGPU dynamics model checkpoint");
    let restored =
        world_model::dynamics::Model::load_checkpoint(&dynamics_config, &device, checkpoint)
            .expect("restore dynamics model checkpoint onto the same WGPU device");
    let restored_posterior = restored
        .observe_mean_field(
            &restored
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            tensor(vec![0.2, -0.1, 0.4, 0.3], [1, 4], &device),
        )
        .expect("observe with restored dynamics model on WGPU");
    let restored_forecast = restored
        .forecast_mean_field(
            &restored_posterior,
            tensor(vec![0.8, 0.2, 0.1, 0.9, 0.7, 0.3], [1, 3, 2], &device),
        )
        .expect("forecast with restored dynamics model on WGPU");
    assert_same_bits(
        &read_f32(restored_forecast.future_observations),
        &forecast_observations,
        "dynamics model observations",
    );
    assert_same_bits(
        &read_f32(restored_forecast.future_latents),
        &forecast_latents,
        "dynamics model latents",
    );

    let mut action_free_layer = DynamicsConfigInput::default();
    action_free_layer.hidden = Field::Set(8);
    action_free_layer.groups = Field::Set(2);
    action_free_layer.classes = Field::Set(3);
    action_free_layer.feature = Field::Set(8);
    action_free_layer.obs_dim = Field::Set(4);
    action_free_layer.n_actions = Field::Set(0);
    let action_free_config = DynamicsConfigInput::resolve_layers(&[action_free_layer])
        .expect("valid action-free dynamics model config");
    assert_eq!(action_free_config.action_dim(), 0);
    let action_free = action_free_config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(0xacf0)))
        .expect("build action-free dynamics model on WGPU");
    let action_free_posterior = action_free
        .observe_mean_field(
            &action_free
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            tensor(vec![0.1, -0.2, 0.3, 0.4], [1, 4], &device),
        )
        .expect("action-free dynamics model observation on WGPU");
    let action_free_forecast = action_free
        .forecast_mean_field(
            &action_free_posterior,
            tensor(Vec::new(), [1, 3, 0], &device),
        )
        .expect("action-free dynamics model forecast on WGPU");
    assert_eq!(action_free_forecast.future_observations.dims(), [1, 3, 4]);
    assert_eq!(action_free_forecast.future_latents.dims(), [1, 3, 6]);
    assert_finite_and_nonzero(
        &read_f32(action_free_forecast.future_observations),
        "action-free dynamics model forecast observations",
    );
    assert_finite_and_nonzero(
        &read_f32(action_free_forecast.future_latents),
        "action-free dynamics model forecast latents",
    );
    let action_free_batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 0),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        Vec::new(),
        vec![true; 2],
        Some(ActionSchema::Continuous {
            lower_bounds: Vec::new(),
            upper_bounds: Vec::new(),
            units: Vec::new(),
            preprocessing: "identity".into(),
        }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("valid action-free WGPU batch");
    let action_free_losses = action_free
        .losses_transitions(
            &action_free_batch,
            &world_model::dynamics::Objective::default(),
            world_model::dynamics::Noise::Keyed {
                key: NoiseKey::new(0xacf1),
                stream: world_model::dynamics::StreamId::new(3),
            },
        )
        .expect("action-free dynamics model losses on WGPU");
    assert_eq!(action_free_losses.reconstruction.dims(), [1]);
    assert_eq!(action_free_losses.kl.dims(), [1]);
    assert!(read_f32(action_free_losses.reconstruction)[0].is_finite());
    assert!(read_f32(action_free_losses.kl)[0].is_finite());
    println!("WORLD_MODEL_WGPU_ACTION_FREE ok");

    let autodiff_device = device.clone().autodiff();
    let trainable_dynamics = dynamics_config
        .build_model_with_init(&autodiff_device, DynamicsInit::Keyed(NoiseKey::new(11)))
        .unwrap();
    mixed_lane_reset_controls(&dynamics_config, &trainable_dynamics, &autodiff_device);
    let observation = tensor(vec![0.2, -0.1, 0.4, 0.3], [1, 4], &autodiff_device).require_grad();
    let actions = tensor(
        vec![0.8, 0.2, 0.1, 0.9, 0.7, 0.3],
        [1, 3, 2],
        &autodiff_device,
    )
    .require_grad();
    let posterior = trainable_dynamics
        .observe_mean_field(
            &trainable_dynamics
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            observation.clone(),
        )
        .expect("dynamics model observation for gradient smoke");
    let forecast = trainable_dynamics
        .forecast_mean_field(&posterior, actions.clone())
        .expect("dynamics model forecast for gradient smoke");
    let gradients = forecast.future_observations.sum().backward();
    let observation_gradient = observation
        .grad(&gradients)
        .expect("dynamics model observation gradient remains attached");
    let action_gradient = actions
        .grad(&gradients)
        .expect("dynamics model action gradient remains attached");
    assert_finite_and_nonzero(
        &read_f32(observation_gradient),
        "dynamics model observation gradient",
    );
    assert_finite_and_nonzero(&read_f32(action_gradient), "dynamics model action gradient");
}

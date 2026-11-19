#![cfg(test)]

use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};
#[cfg(feature = "browser-webgpu")]
use js_sys::Promise;
#[cfg(feature = "browser-webgpu")]
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, DeviceTransitionBatchInput, TransitionDataInput, TransitionMetadata,
    ValidatedBatch, ValidatedTransitionBatch,
};
#[cfg(feature = "browser-flex")]
use world_model::dynamics::Model;
use world_model::dynamics::{
    ConfigInput as DynamicsConfigInput, Init as DynamicsInit, Noise, NoiseKey, Objective, StreamId,
};

#[cfg(any(
    all(feature = "browser-flex", feature = "browser-webgpu"),
    not(any(feature = "browser-flex", feature = "browser-webgpu"))
))]
compile_error!("enable exactly one of browser-flex or browser-webgpu");

wasm_bindgen_test_configure!(run_in_browser);

fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

async fn checked_values<const D: usize>(tensor: Tensor<D>, label: &str) -> Vec<f32> {
    let values = tensor
        .into_data_async()
        .await
        .unwrap_or_else(|error| panic!("{label} async readback failed: {error}"))
        .try_to_vec::<f32>()
        .unwrap_or_else(|error| panic!("{label} was not F32: {error}"));
    assert!(!values.is_empty(), "{label} has no elements");
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{label} has non-finite values: {values:?}"
    );
    values
}

async fn checked_gradient<const D: usize>(
    gradient: Tensor<D>,
    shape: [usize; D],
    label: &str,
) -> Vec<f32> {
    assert_eq!(gradient.dims(), shape, "{label} shape");
    let values = checked_values(gradient, label).await;
    assert!(
        values.iter().any(|value| value.abs() > 1.0e-8),
        "{label} is entirely zero: {values:?}"
    );
    values
}

async fn qualify_attached_gradients(device: &Device) -> (usize, usize) {
    let autodiff_device = device.clone().autodiff();

    let mut layer = DynamicsConfigInput::new(4, 2);
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let dynamics_config = DynamicsConfigInput::resolve_layers(&[layer])
        .expect("small bounded dynamics model gradient config");
    let trainable_dynamics = dynamics_config
        .build_model_with_init(&autodiff_device, DynamicsInit::Keyed(NoiseKey::new(11)))
        .expect("model construction");
    let dynamics_observation =
        tensor(vec![0.2, -0.1, 0.4, 0.3], [1, 4], &autodiff_device).require_grad();
    let dynamics_actions = tensor(
        vec![0.8, 0.2, 0.1, 0.9, 0.7, 0.3],
        [1, 3, 2],
        &autodiff_device,
    )
    .require_grad();
    let posterior = trainable_dynamics
        .observe_mean_field(
            &trainable_dynamics
                .initial_carry(NonZeroUsize::new(1).expect("one sample"))
                .expect("one-lane carry"),
            dynamics_observation.clone(),
        )
        .expect("dynamics model mean-field observation for gradient qualification");
    let forecast = trainable_dynamics
        .forecast_mean_field(&posterior, dynamics_actions.clone())
        .expect("dynamics model forecast for gradient qualification");
    let dynamics_gradients = forecast.future_observations.sum().backward();
    let dynamics_observation_gradient = dynamics_observation
        .grad(&dynamics_gradients)
        .expect("dynamics model observation gradient remains attached");
    let dynamics_action_gradient = dynamics_actions
        .grad(&dynamics_gradients)
        .expect("dynamics model action gradient remains attached");
    let dynamics_observation_values = checked_gradient(
        dynamics_observation_gradient,
        [1, 4],
        "dynamics model observation gradient",
    )
    .await;
    let dynamics_action_values = checked_gradient(
        dynamics_action_gradient,
        [1, 3, 2],
        "dynamics model action gradient",
    )
    .await;

    let groups = [&dynamics_observation_values, &dynamics_action_values];
    let readback_elements = groups.iter().map(|values| values.len()).sum::<usize>();
    assert_eq!(readback_elements, 10, "gradient readback element count");
    (readback_elements, groups.len())
}

/// Runs the legacy sequence objective through `run_sequence_async`, whose host reads (episode
/// window, two-hot reward targets, both mask normalisers) are awaited, then backpropagates its
/// summed losses to the observations. Returns the finite loss-term count and the observation
/// gradient's element count.
async fn qualify_sequence_objective(device: &Device) -> (usize, usize) {
    use world_model::unstable;
    use world_model::unstable::{Dynamics, DynamicsConfig, SequenceInputs};

    let device = device.clone().autodiff();
    let mut config = DynamicsConfig::default();
    config.hidden = 8;
    config.groups = 2;
    config.classes = 3;
    config.feature = 8;
    config.unimix = 0.1;
    config.reward_bins = 5;
    let model = Dynamics::new(&config, &device).expect("small bounded sequence model");
    let (batch, steps) = (1, 3);
    let observations = tensor(
        vec![
            0.2, -0.1, 0.4, 0.3, 0.1, 0.5, -0.2, 0.0, -0.4, 0.2, 0.3, 0.1,
        ],
        [batch, steps, config.obs_dim],
        &device,
    )
    .require_grad();
    let actions = tensor(
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        [batch, steps, config.n_actions],
        &device,
    );
    let rewards = tensor(vec![0.5, -0.25, 1.0], [batch, steps, 1], &device);
    let continues = tensor(vec![1.0, 1.0, 0.0], [batch, steps, 1], &device);
    let mask = tensor(vec![1.0, 1.0, 1.0], [batch, steps], &device);
    let mut draw = 0u16;
    let losses = unstable::run_sequence_async(
        &model,
        &config,
        SequenceInputs {
            observations: &observations,
            actions: &actions,
            rewards: &rewards,
            continues: &continues,
            mask: &mask,
        },
        1,
        || {
            draw += 1;
            f32::from(draw % 7) / 7.0
        },
        &device,
    )
    .await
    .expect("asynchronous sequence objective");
    let terms = [
        losses.recon,
        losses.reward,
        losses.kl,
        losses.open_loop,
        losses.continue_loss,
    ];
    let mut total = Tensor::<1>::zeros([1], &device);
    for (term, label) in terms.into_iter().zip([
        "sequence reconstruction loss",
        "sequence reward loss",
        "sequence KL loss",
        "sequence open-loop loss",
        "sequence continuation loss",
    ]) {
        checked_values(term.clone(), label).await;
        total = total + term;
    }
    let gradients = total.backward();
    let observation_gradient = observations
        .grad(&gradients)
        .expect("sequence observation gradient remains attached");
    let values = checked_gradient(
        observation_gradient,
        [batch, steps, config.obs_dim],
        "sequence observation gradient",
    )
    .await;
    (5, values.len())
}

#[cfg(feature = "browser-flex")]
fn assert_same_bits(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label} element count");
    assert!(
        left.iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "{label} changed across checkpoint roundtrip"
    );
}

async fn qualify_models(device: Device, backend: &str, adapter: Option<String>) {
    let mut layer = DynamicsConfigInput::new(4, 2);
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let dynamics_config =
        DynamicsConfigInput::resolve_layers(&[layer]).expect("small bounded dynamics model config");
    let dynamics = dynamics_config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(11)))
        .expect("model construction");
    let observations = vec![0.2, -0.1, 0.4, 0.3];
    let posterior = dynamics
        .observe(
            &dynamics
                .initial_carry(NonZeroUsize::new(1).expect("one sample"))
                .expect("one-lane carry"),
            tensor(observations.clone(), [1, 4], &device),
            Noise::Keyed {
                key: NoiseKey::new(17),
                stream: StreamId::new(2),
            },
        )
        .expect("keyed dynamics model observation");
    let actions = vec![0.8, 0.2, 0.1, 0.9, 0.7, 0.3];
    let forecast = dynamics
        .forecast_mean_field(&posterior, tensor(actions.clone(), [1, 3, 2], &device))
        .expect("bounded dynamics model forecast");
    assert_eq!(forecast.future_observations.dims(), [1, 3, 4]);
    assert_eq!(forecast.future_latents.dims(), [1, 3, 6]);
    let dynamics_observations =
        checked_values(forecast.future_observations, "dynamics model forecast").await;
    let dynamics_latents = checked_values(forecast.future_latents, "dynamics model latents").await;

    let mut action_free_layer = DynamicsConfigInput::default();
    action_free_layer.hidden = Field::Set(8);
    const ACTION_FREE_GROUPS: usize = 2;
    const ACTION_FREE_CLASSES: usize = 3;
    action_free_layer.groups = Field::Set(ACTION_FREE_GROUPS);
    action_free_layer.classes = Field::Set(ACTION_FREE_CLASSES);
    action_free_layer.feature = Field::Set(8);
    action_free_layer.obs_dim = Field::Set(4);
    action_free_layer.n_actions = Field::Set(0);
    let action_free_config = DynamicsConfigInput::resolve_layers(&[action_free_layer])
        .expect("action-free dynamics model config");
    assert_eq!(action_free_config.action_dim(), 0);
    assert_eq!(
        action_free_config.latent_dim() % ACTION_FREE_CLASSES,
        0,
        "latent width must divide evenly into configured categorical groups"
    );
    let action_free_groups = action_free_config.latent_dim() / ACTION_FREE_CLASSES;
    assert_eq!(action_free_groups, ACTION_FREE_GROUPS);
    let action_free = action_free_config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(0xacf0)))
        .expect("action-free dynamics model construction");
    let action_free_posterior = action_free
        .observe_mean_field(
            &action_free
                .initial_carry(NonZeroUsize::new(1).expect("one sample"))
                .expect("one-lane action-free carry"),
            tensor(vec![0.1, -0.2, 0.3, 0.4], [1, 4], &device),
        )
        .expect("action-free dynamics model mean-field observation");
    let action_free_forecast = action_free
        .forecast_mean_field(
            &action_free_posterior,
            tensor(Vec::new(), [1, 3, 0], &device),
        )
        .expect("action-free dynamics model forecast");
    assert_eq!(action_free_forecast.future_observations.dims(), [1, 3, 4]);
    assert_eq!(action_free_forecast.future_latents.dims(), [1, 3, 6]);
    let action_free_observations = checked_values(
        action_free_forecast.future_observations,
        "action-free dynamics model forecast",
    )
    .await;
    let action_free_latents = checked_values(
        action_free_forecast.future_latents,
        "action-free dynamics model latents",
    )
    .await;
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
    .expect("valid action-free browser batch");
    let action_free_losses = action_free
        .losses_transitions(
            &action_free_batch,
            &Objective::default(),
            Noise::Keyed {
                key: NoiseKey::new(0xacf1),
                stream: StreamId::new(3),
            },
        )
        .expect("action-free dynamics model losses");
    assert_eq!(action_free_losses.reconstruction.dims(), [1]);
    assert_eq!(action_free_losses.kl.dims(), [1]);
    let action_free_reconstruction = checked_values(
        action_free_losses.reconstruction,
        "action-free reconstruction loss",
    )
    .await;
    let action_free_kl = checked_values(action_free_losses.kl, "action-free KL loss").await;

    #[cfg(feature = "browser-flex")]
    {
        let checkpoint = dynamics
            .save_checkpoint()
            .expect("save dynamics model checkpoint");
        let restored = Model::load_checkpoint(&dynamics_config, &device, checkpoint)
            .expect("restore dynamics model checkpoint");
        let restored_posterior = restored
            .observe(
                &restored
                    .initial_carry(NonZeroUsize::new(1).expect("one sample"))
                    .expect("one-lane carry"),
                tensor(observations, [1, 4], &device),
                Noise::Keyed {
                    key: NoiseKey::new(17),
                    stream: StreamId::new(2),
                },
            )
            .expect("keyed dynamics model observation after restore");
        let restored_forecast = restored
            .forecast_mean_field(&restored_posterior, tensor(actions, [1, 3, 2], &device))
            .expect("dynamics model forecast after restore");
        let restored_observations = checked_values(
            restored_forecast.future_observations,
            "restored dynamics model forecast",
        )
        .await;
        let restored_latents = checked_values(
            restored_forecast.future_latents,
            "restored dynamics model latents",
        )
        .await;
        assert_same_bits(
            &dynamics_observations,
            &restored_observations,
            "dynamics model observations",
        );
        assert_same_bits(
            &dynamics_latents,
            &restored_latents,
            "dynamics model latents",
        );
    }

    let ingress = ValidatedBatch::try_from_device(DeviceTransitionBatchInput::new(
        tensor(
            vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
            [1, 2, 4],
            &device,
        ),
        tensor(vec![1.0, 0.0, 0.0, 1.0], [1, 2, 2], &device),
        tensor(vec![0.0, 0.1], [1, 2, 1], &device),
        tensor(vec![1.0, 1.0], [1, 2, 1], &device),
        tensor(vec![1.0, 1.0], [1, 2], &device),
    ))
    .await
    .expect("validated async device ingress");
    assert_eq!(
        (ingress.batch_size(), ingress.steps(), ingress.obs_dim()),
        (1, 2, 4)
    );
    assert_eq!(ingress.action_dim(), 2);
    for (label, values) in [
        ("ingress observations", ingress.observations()),
        ("ingress actions", ingress.actions()),
        ("ingress rewards", ingress.rewards()),
        ("ingress continues", ingress.continues()),
        ("ingress mask", ingress.mask()),
    ] {
        assert!(
            values.iter().all(|value| value.is_finite()),
            "{label} is non-finite"
        );
    }

    let readback_elements = dynamics_observations.len() + dynamics_latents.len();
    let ingress_elements = ingress.observations().len()
        + ingress.actions().len()
        + ingress.rewards().len()
        + ingress.continues().len()
        + ingress.mask().len();
    assert!(readback_elements > 0 && ingress_elements > 0);
    let (gradient_readback_elements, gradient_nonzero_groups) =
        qualify_attached_gradients(&device).await;
    let (sequence_loss_terms, sequence_gradient_elements) =
        qualify_sequence_objective(&device).await;
    wasm_bindgen_test::console_log!(
        "browser summary {}",
        serde_json::json!({
            "mode": backend,
            "backend": backend,
            "adapter": adapter,
            "readback_elements": readback_elements,
            "ingress_elements": ingress_elements,
            "gradient_readback_elements": gradient_readback_elements,
            "gradient_nonzero_groups": gradient_nonzero_groups,
            "checkpoint_roundtrip": cfg!(feature = "browser-flex"),
            "action_free_observation_elements": action_free_observations.len(),
            "action_free_latent_elements": action_free_latents.len(),
            "action_free_reconstruction_elements": action_free_reconstruction.len(),
            "action_free_kl_elements": action_free_kl.len(),
            "action_free_groups": action_free_groups,
            "sequence_loss_terms": sequence_loss_terms,
            "sequence_gradient_elements": sequence_gradient_elements,
        })
    );
}

#[cfg(feature = "browser-flex")]
#[wasm_bindgen_test]
async fn browser_flex_qualifies_actual_models_and_ingress() {
    qualify_models(Device::flex(), "burn-flex-wasm", None).await;
}

#[cfg(feature = "browser-webgpu")]
#[wasm_bindgen::prelude::wasm_bindgen(
    inline_js = "export function delay(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }"
)]
extern "C" {
    fn delay(ms: u32) -> Promise;
}

/// Bound on adapter requests. Headless Chrome may return null while its GPU process
/// initializes Vulkan. Burn requests once; the test retries up to 20 times at 250 ms intervals.
#[cfg(feature = "browser-webgpu")]
const ADAPTER_ATTEMPTS: u32 = 20;
#[cfg(feature = "browser-webgpu")]
const ADAPTER_RETRY_MS: u32 = 250;

#[cfg(feature = "browser-webgpu")]
#[wasm_bindgen_test]
async fn browser_webgpu_qualifies_actual_models_and_ingress() {
    let mut attempt = 1;
    let (device, setup) = loop {
        match Device::wgpu_options().init_with_setup_async().await {
            Ok(initialized) => break initialized,
            Err(error) if attempt < ADAPTER_ATTEMPTS => {
                wasm_bindgen_test::console_log!(
                    "WebGPU adapter attempt {attempt} failed: {error:?}"
                );
                attempt += 1;
                JsFuture::from(delay(ADAPTER_RETRY_MS))
                    .await
                    .expect("timer promise resolves");
            }
            Err(error) => panic!(
                "initialize browser-selected WebGPU adapter after {ADAPTER_ATTEMPTS} attempts: {error:?}"
            ),
        }
    };
    wasm_bindgen_test::console_log!("WebGPU adapter acquired on attempt {attempt}");
    let info = setup.adapter.get_info();
    let identity = format!(
        "name={:?},vendor={:#06x},device={:#06x},type={:?},backend={:?}",
        info.name, info.vendor, info.device, info.device_type, info.backend
    );
    assert!(
        !info.name.trim().is_empty(),
        "adapter identity has no name: {info:?}"
    );
    let backend = format!("{:?}", info.backend);
    assert!(
        backend.contains("WebGpu"),
        "Burn selected a non-browser WebGPU backend: {info:?}"
    );
    // wgpu reports a browser's fallback (software) adapter as `Cpu`. The browser test uses
    // `SOFTWARE_ADAPTER` to identify fallback adapters. This check only lowercases the label; its
    // result parser uses Unicode case folding.
    assert!(
        format!("{:?}", info.device_type) != "Cpu",
        "the browser returned a fallback adapter: {info:?}"
    );
    let name = info.name.to_lowercase();
    let software = [
        "swiftshader",
        "llvmpipe",
        "lavapipe",
        "softpipe",
        "basic render driver",
    ]
    .iter()
    .any(|rasterizer| name.contains(rasterizer))
        || name
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == "warp");
    assert!(
        !software,
        "the browser returned a software rasterizer: {info:?}"
    );
    qualify_models(device, "burn-wgpu-browser", Some(identity)).await;
}

#![cfg(all(feature = "flex", feature = "training"))]

use burn::tensor::{Device, Tensor, TensorData};
use world_model::dynamics::{ConfigInput as DynamicsConfig, Init as DynamicsInit, NoiseKey};

// A central difference of an f32 loss has two error terms. Rounding each loss evaluation to within
// a few ulps contributes up to `ROUNDING_ULPS * ulp(loss) / (2 * EPSILON)`; truncation contributes
// `EPSILON^2 / 6` times the third derivative, covered with any autodiff/finite-difference
// disagreement by `RELATIVE_TOLERANCE`. The x86_64-fma reference stayed below 0.2 of this tolerance
// and at most 3.3e-6. The previous step, 1.0e-3, left the dynamics model observation differences
// one or two loss ulps apart.
const EPSILON: f32 = 1.0e-2;
const ROUNDING_ULPS: f32 = 8.0;
const RELATIVE_TOLERANCE: f32 = 1.0e-3;

fn scalar<const D: usize>(tensor: Tensor<D>) -> f32 {
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("scalar tensor data should convert to f32");
    assert_eq!(values.len(), 1);
    values[0]
}

fn ulp(value: f32) -> f32 {
    assert!(value.is_finite(), "loss {value} is not finite");
    let magnitude = value.abs();
    if magnitude == f32::MAX {
        magnitude - f32::from_bits(magnitude.to_bits() - 1)
    } else {
        f32::from_bits(magnitude.to_bits() + 1) - magnitude
    }
}

fn assert_gradient_matches_central_difference(
    name: &str,
    attached: &[f32],
    values: &[f32],
    numerical: impl Fn(&[f32]) -> f32,
) -> usize {
    assert_eq!(attached.len(), values.len());
    let mut compared = 0;
    let mut nonzero = 0;
    let mut finite_differences = Vec::with_capacity(values.len());
    let rounding = ROUNDING_ULPS * ulp(numerical(values)) / (2.0 * EPSILON);
    for index in 0..values.len() {
        let mut plus = values.to_vec();
        let mut minus = values.to_vec();
        plus[index] += EPSILON;
        minus[index] -= EPSILON;
        let finite_difference = (numerical(&plus) - numerical(&minus)) / (2.0 * EPSILON);
        finite_differences.push(finite_difference);
        let error = (attached[index] - finite_difference).abs();
        let tolerance =
            rounding + RELATIVE_TOLERANCE * attached[index].abs().max(finite_difference.abs());
        assert!(
            error <= tolerance,
            "{name}[{index}]: autodiff {}, central difference {finite_difference}, error {error}, tolerance {tolerance}",
            attached[index]
        );
        compared += 1;
        if attached[index].abs() > 1.0e-5 && finite_difference.abs() > 1.0e-5 {
            nonzero += 1;
        }
    }
    assert!(
        nonzero > 0,
        "{name}: no meaningful nonzero derivatives; autodiff={attached:?}, central_difference={finite_differences:?}"
    );
    compared
}

#[test]
fn dynamics_mean_field_forecast_gradients_match_central_differences() {
    let device = Device::flex().autodiff();
    let config = DynamicsConfig::resolve_layers(&[DynamicsConfig {
        hidden: world_model::config::Field::Set(5),
        groups: world_model::config::Field::Set(2),
        classes: world_model::config::Field::Set(3),
        feature: world_model::config::Field::Set(5),
        obs_dim: world_model::config::Field::Set(3),
        n_actions: world_model::config::Field::Set(2),
        ..Default::default()
    }])
    .unwrap();
    let model = config
        .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(19)))
        .unwrap();
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    // Larger coordinates keep several keyed encoder ReLUs away from their kink.
    let observation_values = [1.7, -3.1, 4.3];
    let action_values = [0.28, -0.36];
    let observation = Tensor::from_data(
        TensorData::new(observation_values.to_vec(), [1, 3]),
        &device,
    )
    .require_grad();
    let action = Tensor::from_data(TensorData::new(action_values.to_vec(), [1, 1, 2]), &device)
        .require_grad();
    let posterior = model
        .observe_mean_field(&carry, observation.clone())
        .unwrap();
    let forecast = model
        .forecast_mean_field(&posterior, action.clone())
        .unwrap();
    let latent_weights = Tensor::from_data(
        TensorData::new(vec![0.0_f32, 1.0, 3.0, 0.0, 2.0, 5.0], [1, 1, 6]),
        &device,
    );
    let loss = forecast.future_latents.mul(latent_weights.clone()).mean();
    let gradients = loss.backward();
    let observation_gradient = observation
        .grad(&gradients)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let action_gradient = action
        .grad(&gradients)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    let numerical_loss = |observations: &[f32], actions: &[f32]| {
        let observation =
            Tensor::from_data(TensorData::new(observations.to_vec(), [1, 3]), &device);
        let action = Tensor::from_data(TensorData::new(actions.to_vec(), [1, 1, 2]), &device);
        let posterior = model.observe_mean_field(&carry, observation).unwrap();
        let forecast = model.forecast_mean_field(&posterior, action).unwrap();
        scalar(forecast.future_latents.mul(latent_weights.clone()).mean())
    };
    let observation_count = assert_gradient_matches_central_difference(
        "dynamics observation",
        &observation_gradient,
        &observation_values,
        |values| numerical_loss(values, &action_values),
    );
    let action_count = assert_gradient_matches_central_difference(
        "dynamics action",
        &action_gradient,
        &action_values,
        |values| numerical_loss(&observation_values, values),
    );
    assert_eq!(observation_count + action_count, 5);
}

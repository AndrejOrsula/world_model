# world_model

Action-conditioned world models for Rust, built on [Burn](https://burn.dev). A dynamics model encodes observations into a latent state and forecasts future observations for a sequence of actions.

## Usage

```toml
[dependencies]
world_model = "0.1"
burn = "0.22"
```

```rust
use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor};
use world_model::dynamics::ConfigInput;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::flex();

    // The default configuration has four observation values and two action values per step.
    let config = ConfigInput::resolve_layers(&[])?;
    let model = config.build_model(&device)?;
    let carry = model.initial_carry(NonZeroUsize::new(1).unwrap())?;

    // Observe one step, then forecast three steps from three actions.
    let observation = Tensor::from_data([[0.1_f32, -0.2, 0.3, 0.4]], &device);
    let posterior = model.observe_mean_field(&carry, observation)?;
    let actions = Tensor::from_data([[[1.0_f32, 0.0], [0.0, 1.0], [1.0, 0.0]]], &device);
    let forecast = model.forecast_mean_field(&posterior, actions)?;

    assert_eq!(forecast.future_observations.dims(), [1, 3, 4]);
    Ok(())
}
```

Enable `training` to fit a model and `checkpoint` to save and load snapshots.

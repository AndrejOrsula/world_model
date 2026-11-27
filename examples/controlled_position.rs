//! # Controlled-position dynamics model example
//!
//! Fits a dynamics model to generated trajectories of a damped integrator on scalar,
//! single-threaded Flex. The integrator exposes position, hides velocity and takes scalar actions.
//!
//! Compares action-conditioned and action-ignored forecasts with persistence, then reloads an
//! inference snapshot and checks that predictions are unchanged.
//!
//! ```text
//! cargo run --locked --example controlled_position --no-default-features --features flex,training,checkpoint -- --steps 2
//! ```

mod support;

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use support::common;
use support::fixture::{self, HISTORY, HORIZONS, MatchedForecast, Split, Trajectory};
use world_model::config::Field;
use world_model::data::{ActionSchema, ValidatedTransitionBatch};
use world_model::dynamics::{
    ConfigInput, Fitter, Init, Model, Noise, NoiseKey, Objective, Recipe, ResolvedConfig, StreamId,
};
use world_model::metrics::SquaredError;

const HISTORY_ORIGINS: [usize; 5] = [3, 19, 35, 51, 64];
const SMOKE_TRAJECTORIES: usize = 8;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print_help();
        return Ok(());
    }
    if cfg!(any(feature = "simd", feature = "rayon")) {
        return Err("controlled_position requires single-threaded scalar Flex. Rebuild without simd or rayon.".into());
    }
    let steps = parse_steps(&args)?;

    let train = fixture::generate(Split::Train);
    let validation = fixture::generate(Split::Validation);
    let excitation = fixture::training_excitation_ratio(&train);
    if excitation < fixture::MIN_TRAIN_EXCITATION_RATIO {
        return Err(format!(
            "train control excitation ratio {excitation:.4} is below the {} bound",
            fixture::MIN_TRAIN_EXCITATION_RATIO
        )
        .into());
    }
    println!(
        "fixture: train={} validation={} transitions={} fit_steps={steps} history={} horizons={:?} train_excitation_ratio={excitation:.4}",
        train.len(),
        validation.len(),
        fixture::TRANSITIONS,
        HISTORY,
        HORIZONS
    );

    let device = Device::flex().autodiff();
    let config = controlled_position_config()?;
    let objective = Objective::default();
    let recipe = Recipe::controlled_reconstruction_kl_v1(objective)
        .with_reconstruction_weight(1.0)?
        .with_learning_rate(1e-3)?;
    let conditional_batch = support::training_data::batch(&train, false)?;
    let ignored_batch = support::training_data::batch(&train, true)?;

    let conditional = fit(
        config.clone(),
        recipe.clone(),
        &device,
        &conditional_batch,
        steps,
        2026,
    )?;
    let ignored = fit(config.clone(), recipe, &device, &ignored_batch, steps, 2027)?;

    println!("Comparing the same trajectories, start steps, horizons and target indices.");
    for horizon in HORIZONS {
        let matched = smoke_targets(&validation, horizon);
        let conditional_rmse = score(&conditional, &validation, &matched, &device, false)?;
        let ignored_rmse = score(&ignored, &validation, &matched, &device, true)?;
        let persistence_rmse =
            trajectory_mean_rmse(&matched, |row| f64::from(row.target - row.persistence))?;
        println!(
            "horizon={horizon:>2} conditional_rmse={conditional_rmse:.5} action_ignored_rmse={ignored_rmse:.5} persistence_rmse={persistence_rmse:.5} n={}",
            matched.len()
        );
    }

    #[cfg(feature = "checkpoint")]
    snapshot_roundtrip(&conditional, &config, &device, &validation)?;

    println!("Example complete. These scores cover the validation subset only.");
    Ok(())
}

fn controlled_position_config() -> Result<ResolvedConfig, Box<dyn std::error::Error>> {
    let mut layer = ConfigInput::new(1, 1);
    layer.hidden = Field::Set(32);
    layer.groups = Field::Set(4);
    layer.classes = Field::Set(4);
    layer.feature = Field::Set(32);
    layer.action_schema = Field::Set(ActionSchema::Continuous {
        lower_bounds: vec![-1.0],
        upper_bounds: vec![1.0],
        units: vec!["unitless".to_owned()],
        preprocessing: "identity".to_owned(),
    });
    Ok(ConfigInput::resolve_layers(&[layer])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controlled_position_config_keeps_the_original_model_values() {
        let config = controlled_position_config().unwrap();
        assert_eq!(config.hidden(), 32);
        assert_eq!(config.latent_dim(), 16);
        assert_eq!(config.obs_dim(), 1);
        assert_eq!(config.action_dim(), 1);
        assert_eq!(config.feature_dim(), 32);
        assert_eq!(
            config.action_schema(),
            &ActionSchema::Continuous {
                lower_bounds: vec![-1.0],
                upper_bounds: vec![1.0],
                units: vec!["unitless".to_owned()],
                preprocessing: "identity".to_owned(),
            }
        );
    }
}

fn fit(
    config: ResolvedConfig,
    recipe: Recipe,
    device: &Device,
    batch: &ValidatedTransitionBatch,
    steps: usize,
    init_seed: u64,
) -> Result<Model, Box<dyn std::error::Error>> {
    // Separate keyed streams keep the action-ignored control independently initialized.
    let init = Init::Keyed(NoiseKey::new(init_seed));
    let mut fitter = Fitter::new_with_init(config, recipe, device, init)?;
    let batch = fitter.model().prepare_transitions(batch)?;
    for step in 0..steps {
        let outcome = fitter.step_prepared(
            &batch,
            Noise::Keyed {
                key: NoiseKey::new(0xfeed_0000 + init_seed),
                stream: StreamId::new(step as u64),
            },
        )?;
        let report = common::block_on(outcome.loss_report())?;
        println!(
            "fit seed={init_seed} step={} reconstruction={:.5} kl={:.5}",
            step + 1,
            report.reconstruction,
            report.kl
        );
    }
    Ok(fitter.into_parts().0)
}

fn smoke_targets(data: &[Trajectory], horizon: usize) -> Vec<MatchedForecast> {
    data.iter()
        .take(SMOKE_TRAJECTORIES)
        .enumerate()
        .flat_map(|(trajectory_id, trajectory)| {
            HISTORY_ORIGINS
                .into_iter()
                .map(move |origin| (trajectory_id, trajectory, origin))
                .filter(move |(_, _, origin)| origin + horizon <= fixture::TRANSITIONS)
                .map(move |(trajectory_id, trajectory, origin)| {
                    let one = fixture::matched_forecasts(std::slice::from_ref(trajectory), horizon);
                    let mut row = one
                        .into_iter()
                        .find(|item| item.origin.origin == origin)
                        .expect("selected origin is admissible");
                    row.origin.trajectory = trajectory_id;
                    row
                })
        })
        .collect()
}

fn score(
    model: &Model,
    data: &[Trajectory],
    matched: &[MatchedForecast],
    device: &Device,
    action_ignored: bool,
) -> Result<f64, Box<dyn std::error::Error>> {
    let model = model.clone().no_grad();
    let mut errors = vec![SquaredError::new(); data.len()];
    for row in matched {
        let trajectory = &data[row.origin.trajectory];
        let first_history = row.origin.origin + 1 - HISTORY;
        let mut carry = model.initial_carry(NonZeroUsize::new(1).expect("one sample"))?;
        let mut last_posterior = None;
        for t in first_history..=row.origin.origin {
            let observation = Tensor::from_data(
                TensorData::new(vec![trajectory.positions[t]], [1, 1]),
                device,
            );
            let posterior = model.observe_mean_field(&carry, observation)?;
            if t < row.origin.origin {
                let action = Tensor::from_data(
                    TensorData::new(
                        vec![if action_ignored {
                            0.0
                        } else {
                            trajectory.controls[t]
                        }],
                        [1, 1],
                    ),
                    device,
                );
                carry = model.advance(&posterior, action)?;
            } else {
                last_posterior = Some(posterior);
            }
        }
        let actions = Tensor::from_data(
            TensorData::new(
                if action_ignored {
                    vec![0.0; row.origin.horizon]
                } else {
                    trajectory.controls[row.origin.origin..row.origin.origin + row.origin.horizon]
                        .to_vec()
                },
                [1, row.origin.horizon, 1],
            ),
            device,
        );
        let prediction = model
            .forecast_mean_field(last_posterior.as_ref().expect("history posterior"), actions)?
            .future_observations;
        let values = common::block_on(prediction.into_data_async())?.try_to_vec::<f32>()?;
        let predicted = f64::from(*values.last().expect("nonempty forecast"));
        errors[row.origin.trajectory].update(predicted, f64::from(row.target))?;
    }
    let per_trajectory = errors
        .iter()
        .filter(|trajectory| trajectory.count() > 0)
        .map(SquaredError::rmse)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(per_trajectory.iter().copied().sum::<f64>() / per_trajectory.len() as f64)
}

#[cfg(feature = "checkpoint")]
fn snapshot_roundtrip(
    model: &Model,
    config: &ResolvedConfig,
    device: &Device,
    validation: &[Trajectory],
) -> Result<(), Box<dyn std::error::Error>> {
    let checkpoint = model.save_checkpoint()?;
    let restored = Model::load_checkpoint(config, device, checkpoint)?;
    let sample = smoke_targets(validation, 1);
    let before = score(model, validation, &sample, device, false)?;
    let after = score(&restored, validation, &sample, device, false)?;
    if before.to_bits() != after.to_bits() {
        return Err(format!(
            "inference snapshot changed validation predictions: {before} != {after}"
        )
        .into());
    }
    println!("inference snapshot reload: prediction score bit-identical ({before:.6})");
    Ok(())
}

fn trajectory_mean_rmse(
    matched: &[MatchedForecast],
    error: impl Fn(&MatchedForecast) -> f64,
) -> Result<f64, Box<dyn std::error::Error>> {
    let mut grouped = BTreeMap::<usize, SquaredError>::new();
    for row in matched {
        grouped
            .entry(row.origin.trajectory)
            .or_default()
            .update(error(row), 0.0)?;
    }
    let per_trajectory = grouped
        .values()
        .map(SquaredError::rmse)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(per_trajectory.iter().sum::<f64>() / grouped.len() as f64)
}

fn parse_steps(args: &[String]) -> Result<usize, Box<dyn std::error::Error>> {
    let mut steps = 2usize;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--steps" {
            let value = args.get(index + 1).ok_or("--steps requires an integer")?;
            steps = value.parse()?;
            index += 2;
        } else {
            return Err(format!("unknown argument: {}", args[index]).into());
        }
    }
    if !(1..=32).contains(&steps) {
        return Err("--steps must be between 1 and 32".into());
    }
    Ok(steps)
}

fn print_help() {
    println!(
        "Usage: cargo run --example controlled_position --features training,checkpoint -- [--steps N]
  --steps N    Fit steps on generated data (default 2, range 1..=32).

Runs on single-threaded scalar Flex. Compares action-conditioned and action-ignored forecasts with
persistence on a validation subset, then checks an inference snapshot reload."
    );
}

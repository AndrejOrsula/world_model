//! # Cascaded tanks with overflow example
//!
//! Fits a dynamics model to the [Cascaded Tanks v1](https://doi.org/10.4121/12960104.v1) benchmark on
//! single-threaded scalar Flex. Pump voltage drives the model, which predicts the lower-tank level
//! every four seconds. Download `dataBenchmark.csv` from
//! [4TU.ResearchData](https://data.4tu.nl/articles/dataset/Cascaded_Tanks_Benchmark_Combining_Soft_and_Hard_Nonlinearities/12960104)
//! (CC BY-SA 4.0, by Schoukens, Mattsson, Wigren and Noël).
//!
//! ```text
//! cargo run --locked --example cascaded_tanks --no-default-features --features flex,training,checkpoint -- --data dataBenchmark.csv --epochs 2
//! ```
//!
//! Fits use estimation samples 0–767 and select the epoch with the lowest free-run RMSE on samples
//! 818–1023. The example compares fits with and without pump-voltage input. `--validation` also
//! scores both on the validation record after a 50-sample warm-up, next to persistence and
//! ARX(4,4) baselines.

#[path = "support/common.rs"]
#[allow(
    dead_code,
    reason = "Each example uses a different subset of the shared helpers"
)]
mod common;
mod tanks_support;

use std::error::Error;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use tanks_support::{Record, Stats};
use world_model::dynamics::{
    Fitter, Init, Model, Noise, NoiseKey, Objective, Recipe, ResolvedConfig, StreamId,
};

const MAX_EPOCHS: usize = 240;
const DEFAULT_EPOCHS: usize = 2;
const WINDOWS_PER_MINIBATCH: usize = 4;

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse(std::env::args().skip(1).collect())?;
    if args.help {
        print_help();
        return Ok(());
    }
    if cfg!(any(feature = "simd", feature = "rayon")) {
        return Err(
            "cascaded_tanks requires single-threaded scalar Flex. Rebuild without simd or rayon."
                .into(),
        );
    }

    let (estimate, validation) = Record::read_official_csv(&args.data)?;
    let stats = Stats::from_estimation(&estimate)?;
    let config = model_config(&stats)?;
    let recipe = recipe()?;
    let device = Device::flex().autodiff();
    println!(
        "source={} license={} Ts={}s sha256={} fit=0..767 selection=818..1023",
        tanks_support::SOURCE_URL,
        tanks_support::LICENSE,
        tanks_support::SAMPLE_PERIOD_SECONDS,
        estimate.source_file_sha256
    );

    let mut fitted = Vec::with_capacity(2);
    for ignored in [false, true] {
        let (model, score) = fit(
            &config,
            &recipe,
            &device,
            &estimate,
            &stats,
            ignored,
            args.seed,
            args.epochs,
        )?;
        println!(
            "{} selection_rmse_v={score:.6}",
            if ignored {
                "action_ignored"
            } else {
                "conditional"
            }
        );
        fitted.push((model, ignored));
    }

    if args.validation {
        for (model, ignored) in &fitted {
            let score = validation_score(model, &validation, &stats, *ignored, &device)?;
            println!(
                "{} validation_rmse_v={score:.6}",
                if *ignored {
                    "action_ignored"
                } else {
                    "conditional"
                }
            );
        }
        let persistence = vec![
            validation.level_v[tanks_support::TEST_WARMUP - 1];
            tanks_support::SAMPLE_COUNT - tanks_support::TEST_WARMUP
        ];
        let persistence_score = tanks_support::rmse(
            &persistence,
            &validation.level_v[tanks_support::TEST_WARMUP..],
        )?;
        let arx = tanks_support::arx44(&estimate)?;
        let arx_score = tanks_support::arx_score(&validation, &arx, tanks_support::TEST_WARMUP)?;
        println!("persistence validation_rmse_v={persistence_score:.6}");
        println!("arx44 validation_rmse_v={arx_score:.6}");
    }
    Ok(())
}

/// 128 hidden units, 8 groups of 8 classes, and feature width 128.
fn model_config(stats: &Stats) -> Result<ResolvedConfig, Box<dyn Error>> {
    common::scalar_dynamics_config(128, 8, 8, 128, stats.action_schema.clone())
}

fn recipe() -> Result<Recipe, Box<dyn Error>> {
    Ok(
        Recipe::controlled_reconstruction_kl_v1(Objective::default())
            .with_reconstruction_weight(1.0)?
            .with_learning_rate(1e-3)?,
    )
}

/// Fit for `epochs` epochs, keep the epoch with the best selection score, and check that an
/// inference snapshot reproduces its predictions. Returns the kept model and its score.
#[allow(clippy::too_many_arguments)]
fn fit(
    config: &ResolvedConfig,
    recipe: &Recipe,
    device: &Device,
    record: &Record,
    stats: &Stats,
    ignore_actions: bool,
    seed: u64,
    epochs: usize,
) -> Result<(Model, f64), Box<dyn Error>> {
    device.seed(seed);
    let mut fitter = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        device,
        Init::Keyed(NoiseKey::new(seed)),
    )?;
    let mut best_model = fitter.model().clone();
    let mut best_score = f64::INFINITY;
    for epoch in 0..epochs {
        for start in (0..tanks_support::TRAIN_WINDOW_COUNT).step_by(WINDOWS_PER_MINIBATCH) {
            let end = (start + WINDOWS_PER_MINIBATCH).min(tanks_support::TRAIN_WINDOW_COUNT);
            let batch = tanks_support::training_batch(record, stats, ignore_actions, start..end)?;
            let _ = fitter.step(&batch, fit_noise(seed, epoch, start))?;
        }
        let candidate = fitter.model().clone();
        let score = selection_score(&candidate, record, stats, ignore_actions, device)?;
        if !score.is_finite() {
            return Err(format!("epoch {epoch} selection score is not finite").into());
        }
        if score < best_score {
            best_score = score;
            best_model = candidate;
        }
    }
    snapshot_roundtrip(&best_model, config, record, stats, ignore_actions, device)?;
    Ok((best_model, best_score))
}

fn fit_noise(seed: u64, epoch: usize, start: usize) -> Noise {
    Noise::Keyed {
        key: NoiseKey::new(seed ^ 0x7461_6e6b),
        stream: StreamId::new((epoch * tanks_support::TRAIN_WINDOW_COUNT + start) as u64),
    }
}

fn selection_score(
    model: &Model,
    record: &Record,
    stats: &Stats,
    ignored: bool,
    device: &Device,
) -> Result<f64, Box<dyn Error>> {
    let predictions = selection_predictions(model, record, stats, ignored, device)?;
    tanks_support::rmse(
        &predictions,
        &record.level_v[tanks_support::SELECTION_START..tanks_support::SELECTION_END],
    )
}

fn selection_predictions(
    model: &Model,
    record: &Record,
    stats: &Stats,
    ignored: bool,
    device: &Device,
) -> Result<Vec<f32>, Box<dyn Error>> {
    rollout_from_warmup(
        model,
        record,
        stats,
        ignored,
        tanks_support::FIT_END,
        tanks_support::SELECTION_START,
        tanks_support::SELECTION_END - tanks_support::SELECTION_START,
        device,
    )
}

fn validation_score(
    model: &Model,
    record: &Record,
    stats: &Stats,
    ignored: bool,
    device: &Device,
) -> Result<f64, Box<dyn Error>> {
    let predicted = rollout_from_warmup(
        model,
        record,
        stats,
        ignored,
        0,
        tanks_support::TEST_WARMUP,
        tanks_support::SAMPLE_COUNT - tanks_support::TEST_WARMUP,
        device,
    )?;
    tanks_support::rmse(&predicted, &record.level_v[tanks_support::TEST_WARMUP..])
}

/// Observe `start..end`, then forecast `steps` levels in volts from the last posterior.
#[allow(clippy::too_many_arguments)]
fn rollout_from_warmup(
    model: &Model,
    record: &Record,
    stats: &Stats,
    ignored: bool,
    start: usize,
    end: usize,
    steps: usize,
    device: &Device,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let scoring_model = model.clone().no_grad();
    let mut carry =
        scoring_model.initial_carry(NonZeroUsize::new(1).ok_or("one lane required")?)?;
    let mut posterior = None;
    for t in start..end {
        let obs = Tensor::from_data(
            TensorData::new(vec![stats.norm_level(record.level_v[t])], [1, 1]),
            device,
        );
        let current = scoring_model.observe_mean_field(&carry, obs)?;
        if t + 1 < end {
            carry = scoring_model.advance(&current, action(record, stats, t, ignored, device))?;
        } else {
            posterior = Some(current);
        }
    }
    let actions = (end - 1..end - 1 + steps)
        .map(|t| {
            if ignored {
                0.0
            } else {
                stats.norm_input(record.input_v[t])
            }
        })
        .collect::<Vec<_>>();
    let forecast = scoring_model.forecast_mean_field(
        posterior.as_ref().ok_or("warm-up requires observations")?,
        Tensor::from_data(TensorData::new(actions, [1, steps, 1]), device),
    )?;
    let normalized =
        common::block_on(forecast.future_observations.into_data_async())?.try_to_vec::<f32>()?;
    Ok(normalized
        .into_iter()
        .map(|value| stats.denorm_level(value))
        .collect())
}

fn action(record: &Record, stats: &Stats, t: usize, ignored: bool, device: &Device) -> Tensor<2> {
    let value = if ignored {
        0.0
    } else {
        stats.norm_input(record.input_v[t])
    };
    Tensor::from_data(TensorData::new(vec![value], [1, 1]), device)
}

fn snapshot_roundtrip(
    model: &Model,
    config: &ResolvedConfig,
    record: &Record,
    stats: &Stats,
    ignored: bool,
    device: &Device,
) -> Result<(), Box<dyn Error>> {
    let before = selection_predictions(model, record, stats, ignored, device)?;
    let restored = Model::load_checkpoint(config, device, model.save_checkpoint()?)?;
    let after = selection_predictions(&restored, record, stats, ignored, device)?;
    if prediction_bits(&before) != prediction_bits(&after) {
        return Err("inference snapshot changed selection predictions".into());
    }
    Ok(())
}

fn prediction_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[derive(Debug)]
struct Args {
    data: PathBuf,
    epochs: usize,
    seed: u64,
    validation: bool,
    help: bool,
}

impl Args {
    fn parse(raw: Vec<String>) -> Result<Self, Box<dyn Error>> {
        if raw.iter().any(|arg| arg == "--help" || arg == "-h") {
            return Ok(Self {
                data: PathBuf::new(),
                epochs: DEFAULT_EPOCHS,
                seed: 1,
                validation: false,
                help: true,
            });
        }
        let (mut data, mut epochs, mut seed, mut validation) = (None, None, None, false);
        let mut args = raw.into_iter();
        while let Some(arg) = args.next() {
            if arg == "--validation" {
                validation = true;
                continue;
            }
            let slot = match arg.as_str() {
                "--data" => &mut data,
                "--epochs" => &mut epochs,
                "--seed" => &mut seed,
                other => return Err(format!("unknown argument: {other}").into()),
            };
            if slot.is_some() {
                return Err(format!("duplicate {arg} argument").into());
            }
            *slot = Some(
                args.next()
                    .ok_or_else(|| format!("{arg} requires a value"))?,
            );
        }
        let epochs = match epochs {
            Some(value) => value
                .parse()
                .map_err(|error| format!("invalid --epochs value {value:?}: {error}"))?,
            None => DEFAULT_EPOCHS,
        };
        if !(1..=MAX_EPOCHS).contains(&epochs) {
            return Err(format!("--epochs must be in 1..={MAX_EPOCHS}").into());
        }
        let seed = match seed {
            Some(value) => value
                .parse()
                .map_err(|error| format!("invalid --seed value {value:?}: {error}"))?,
            None => 1,
        };
        Ok(Self {
            data: PathBuf::from(data.ok_or("--data PATH is required")?),
            epochs,
            seed,
            validation,
            help: false,
        })
    }
}

fn print_help() {
    println!(
        "Usage: cascaded_tanks --data dataBenchmark.csv [--epochs N] [--seed N] [--validation]
  --data PATH     Official Cascaded Tanks v1 CSV.
  --epochs N      Fit epochs, 1..={MAX_EPOCHS} (default {DEFAULT_EPOCHS}).
  --seed N        Initialization and noise seed (default 1).
  --validation    Also score the fits and baselines on the validation record.

Runs on single-threaded scalar Flex."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Result<Args, Box<dyn Error>> {
        Args::parse(values.iter().map(|value| (*value).to_owned()).collect())
    }

    #[test]
    fn cli_requires_data_and_bounds_epochs() {
        let parsed = args(&["--data", "data.csv", "--epochs", "3", "--validation"]).unwrap();
        assert_eq!(parsed.data, PathBuf::from("data.csv"));
        assert_eq!(parsed.epochs, 3);
        assert!(parsed.validation);
        assert!(args(&["--help"]).unwrap().help);
        assert!(args(&["--bogus", "--help"]).unwrap().help);
        assert!(args(&[]).is_err());
        assert!(args(&["--data", "a.csv", "--data", "b.csv"]).is_err());
        assert!(args(&["--data", "a.csv", "--seed", "1", "--seed", "2"]).is_err());
        assert!(
            args(&["--data", "a.csv", "--epochs", "x"])
                .unwrap_err()
                .to_string()
                .contains("--epochs")
        );
        assert!(args(&["--data", "a.csv", "--epochs", "0"]).is_err());
        assert!(args(&["--data", "a.csv", "--epochs", "241"]).is_err());
        assert!(args(&["--data", "a.csv", "--unknown"]).is_err());
    }

    #[test]
    fn snapshot_reload_reproduces_selection_predictions() {
        let record = Record {
            input_v: (0..tanks_support::SAMPLE_COUNT)
                .map(|index| (index as f32 * 0.031).sin() + index as f32 * 0.0001)
                .collect(),
            level_v: (0..tanks_support::SAMPLE_COUNT)
                .map(|index| (index as f32 * 0.019).cos() * 0.2 + index as f32 * 0.0002)
                .collect(),
            source_file_sha256: "synthetic".into(),
        };
        let stats = Stats::from_estimation(&record).expect("synthetic estimation stats");
        let config = common::scalar_dynamics_config(4, 2, 3, 4, stats.action_schema.clone())
            .expect("small synthetic model config");
        let device = Device::flex().autodiff();
        device.seed(19);
        let fitter = Fitter::new_with_init(
            config.clone(),
            recipe().expect("recipe"),
            &device,
            Init::Keyed(NoiseKey::new(19)),
        )
        .expect("model initialization");
        let predictions = selection_predictions(fitter.model(), &record, &stats, false, &device)
            .expect("selection predictions");
        assert_eq!(predictions.len(), 206);
        snapshot_roundtrip(fitter.model(), &config, &record, &stats, false, &device)
            .expect("snapshot reload reproduces predictions");
    }
}

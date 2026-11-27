use std::fs;
use std::path::{Path, PathBuf};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use world_model::snapshot::{Checkpoint, TrainerCheckpoint};
use world_model_web::AXES;
use world_model_web::engine::{ForecastRequest, ForecastResponse, Lab, TrainReport};

const DEFAULT_SEED: u64 = 20_261_026;
const DEFAULT_STEPS: u64 = 1_200;
const HELD_OUT_EPISODES: usize = 48;
const USAGE: &str = "syntheticgantry --output DIR [--seed N] [--steps N]";

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct Metrics {
    held_out_episodes: usize,
    seed: u64,
    horizons: Vec<HorizonMetric>,
    action_response_sign_accuracy_h4: f32,
    action_response_sign_matches_h4: usize,
    action_response_sign_cases_h4: usize,
    action_response_expected_cases_h4: usize,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct HorizonMetric {
    horizon: usize,
    rmse: f32,
    persistence_rmse: f32,
    relative_improvement: f32,
}

#[derive(Serialize)]
struct Provenance {
    schema: u32,
    generator: &'static str,
    generator_version: u32,
    training_seed: u64,
    training_updates: u64,
    episodes_per_update: usize,
    transitions_per_episode: usize,
    model_config: String,
    recipe: &'static str,
    deterministic_replay: bool,
    checkpoint_roundtrip: bool,
    minimum_relative_improvement_h1_h4_h8: f32,
    minimum_action_response_sign_accuracy_h4: f32,
    held_out: Metrics,
    artifacts: Vec<ArtifactDigest>,
}

#[derive(Serialize)]
struct ArtifactDigest {
    path: &'static str,
    bytes: usize,
    sha256: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run(std::env::args().skip(1), &mut |line: &str| {
        println!("{line}");
    })
}

/// Runs the command line `arguments`, passing every standard output line to `emit`.
fn run(
    arguments: impl Iterator<Item = String>,
    emit: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    match parse_args(arguments)? {
        Command::Help => {
            emit(USAGE);
            Ok(())
        }
        Command::Generate(args) => generate(&args, emit),
    }
}

fn generate(args: &Args, emit: &mut dyn FnMut(&str)) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(&args.output)?;
    let mut lab = Lab::try_new(args.seed)?;
    train(&mut lab, args.steps, emit)?;
    publish(&lab, args.seed, &args.output, emit)
}

fn train(
    lab: &mut Lab,
    steps: u64,
    emit: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    for update in 1..=steps {
        let report = lab.train_step_sync()?;
        if reports_progress(update, steps) {
            emit(&progress_line(&report));
        }
    }
    Ok(())
}

fn reports_progress(update: u64, steps: u64) -> bool {
    update == 1 || update.is_multiple_of(100) || update == steps
}

fn progress_line(report: &TrainReport) -> String {
    serde_json::json!({
        "type": "progress",
        "updates": report.updates,
        "reconstruction_loss": report.reconstruction_loss,
        "kl_loss": report.kl_loss
    })
    .to_string()
}

/// Checks the trained `lab` on separate test data, then writes its files to `output`.
fn publish(
    lab: &Lab,
    seed: u64,
    output: &Path,
    emit: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let (inference, trainer) = verify_replay_and_snapshot(lab, seed)?;
    let held_out = evaluate(lab, seed.wrapping_add(0x4845_4c44_4f55_5400))?;
    emit(&evaluation_line(&held_out));
    check_gates(&held_out)?;
    let provenance = write_artifacts(output, lab, seed, &inference, &trainer, held_out)?;
    emit(&success_line(
        output,
        lab.fitter().fit_steps(),
        &provenance.held_out,
        &provenance.artifacts,
    ));
    Ok(())
}

fn evaluation_line(held_out: &Metrics) -> String {
    serde_json::json!({"type": "evaluation", "metrics": held_out}).to_string()
}

fn success_line(
    output: &Path,
    updates: u64,
    held_out: &Metrics,
    artifacts: &[ArtifactDigest],
) -> String {
    serde_json::json!({
        "type": "success",
        "marker": "SYNTHETIC_GANTRY_STARTER_READY",
        "output": output,
        "updates": updates,
        "held_out": held_out,
        "artifacts": artifacts
    })
    .to_string()
}

/// Check that held-out forecasts improve enough and respond to actions correctly.
fn check_gates(held_out: &Metrics) -> Result<(), Box<dyn std::error::Error>> {
    if held_out
        .horizons
        .iter()
        .take(3)
        .any(|metric| metric.relative_improvement < 0.15)
    {
        return Err(format!(
            "held-out forecast improvement below 15%: {}",
            serde_json::to_string(&held_out.horizons)?
        )
        .into());
    }
    if held_out.action_response_sign_cases_h4 != held_out.action_response_expected_cases_h4 {
        return Err(format!(
            "held-out action responses: observed {}, expected {}",
            held_out.action_response_sign_cases_h4, held_out.action_response_expected_cases_h4
        )
        .into());
    }
    if held_out.action_response_sign_accuracy_h4 < 0.95 {
        return Err(format!(
            "held-out action accuracy {} is below 0.95",
            held_out.action_response_sign_accuracy_h4
        )
        .into());
    }
    Ok(())
}

/// Writes the four checkpoint artifacts and then `provenance.json` into `output`.
fn write_artifacts(
    output: &Path,
    lab: &Lab,
    seed: u64,
    inference: &Checkpoint,
    trainer: &TrainerCheckpoint,
    held_out: Metrics,
) -> Result<Provenance, Box<dyn std::error::Error>> {
    let outputs = [
        ("manifest.json", inference.manifest_json().as_bytes()),
        ("weights.bin", inference.weights()),
        ("trainer.json", trainer.manifest_json().as_bytes()),
        ("optimizer.bin", trainer.optimizer_bytes()),
    ];
    for (name, bytes) in outputs {
        write_atomic(&output.join(name), bytes)?;
    }
    let digests = outputs
        .iter()
        .map(|(name, bytes)| ArtifactDigest {
            path: name,
            bytes: bytes.len(),
            sha256: hex_digest(Sha256::digest(bytes).as_slice()),
        })
        .collect();
    let provenance = Provenance {
        schema: 1,
        generator: "world_model_web::training_data::generate_batch",
        generator_version: 3,
        training_seed: seed,
        training_updates: lab.fitter().fit_steps(),
        episodes_per_update: world_model_web::training_data::EPISODES,
        transitions_per_episode: world_model_web::training_data::TRANSITIONS,
        model_config: serde_json::to_string(&lab.describe_value().model)?,
        recipe: "dynamics_controlled_reconstruction_kl_v1_gantry_displacement_dm_start_conditioned_free_bits_0.1_balance_1.0_scale_0.2",
        deterministic_replay: true,
        checkpoint_roundtrip: true,
        minimum_relative_improvement_h1_h4_h8: 0.15,
        minimum_action_response_sign_accuracy_h4: 0.95,
        held_out,
        artifacts: digests,
    };
    write_atomic(
        &output.join("provenance.json"),
        &serde_json::to_vec_pretty(&provenance)?,
    )?;
    Ok(provenance)
}

fn replay_request() -> ForecastRequest {
    ForecastRequest {
        schema: world_model_web::PROTOCOL_SCHEMA,
        seed: 741,
        start: [0.25, -0.15, 0.2, -0.1],
        horizon: 8,
        command: [0.75, -0.5],
        payload: 0.8,
    }
}

fn verify_replay_and_snapshot(
    lab: &Lab,
    seed: u64,
) -> Result<(Checkpoint, TrainerCheckpoint), Box<dyn std::error::Error>> {
    let request = replay_request();
    let first = world_model_web::block_on(lab.forecast(request.clone()))?;
    require_forecast(
        lab,
        &request,
        &first,
        "same-seed forecast replay changed outputs",
    )?;
    let (inference, trainer) = lab.fitter().save_trainer(None)?;
    let restored = restore_lab(seed, &inference, &trainer)?;
    require_forecast(
        &restored,
        &request,
        &first,
        "inference/trainer checkpoint roundtrip changed outputs",
    )?;
    Ok((inference, trainer))
}

/// Fails with `message` unless `lab` answers `request` with exactly `expected`.
fn require_forecast(
    lab: &Lab,
    request: &ForecastRequest,
    expected: &ForecastResponse,
    message: &'static str,
) -> Result<(), Box<dyn std::error::Error>> {
    let actual = world_model_web::block_on(lab.forecast(request.clone()))?;
    if *expected != actual {
        return Err(message.into());
    }
    Ok(())
}

fn restore_lab(
    seed: u64,
    inference: &Checkpoint,
    trainer: &TrainerCheckpoint,
) -> Result<Lab, Box<dyn std::error::Error>> {
    let mut restored = Lab::try_new(seed)?;
    restored.load_starter(
        inference.manifest_json().to_owned(),
        inference.weights().to_vec(),
        trainer.manifest_json().to_owned(),
        trainer.optimizer_bytes().to_vec(),
    )?;
    Ok(restored)
}

#[derive(Debug, PartialEq)]
struct Args {
    output: PathBuf,
    seed: u64,
    steps: u64,
}

#[derive(Debug, PartialEq)]
enum Command {
    Help,
    Generate(Args),
}

/// Option values collected so far; `output` stays unset until `--output` supplies one.
struct Options {
    output: Option<PathBuf>,
    seed: u64,
    steps: u64,
}

impl Options {
    fn set(
        &mut self,
        flag: &str,
        values: &mut impl Iterator<Item = String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match flag {
            "--output" => self.output = values.next().map(PathBuf::from),
            "--seed" => self.seed = number(values.next(), "--seed needs a value")?,
            "--steps" => self.steps = number(values.next(), "--steps needs a value")?,
            other => return Err(format!("unknown argument: {other}").into()),
        }
        Ok(())
    }

    fn into_args(self) -> Result<Args, Box<dyn std::error::Error>> {
        let output = self.output.ok_or("--output DIR is required")?;
        if self.steps == 0 || self.steps > world_model_web::engine::MAX_TRAIN_UPDATES {
            return Err("--steps must be within 1..=2000".into());
        }
        Ok(Args {
            output,
            seed: self.seed,
            steps: self.steps,
        })
    }
}

fn number(value: Option<String>, missing: &'static str) -> Result<u64, Box<dyn std::error::Error>> {
    Ok(value.ok_or(missing)?.parse()?)
}

/// Parses the arguments after the program name. The first help flag wins over whatever follows.
fn parse_args(
    mut arguments: impl Iterator<Item = String>,
) -> Result<Command, Box<dyn std::error::Error>> {
    let mut options = Options {
        output: None,
        seed: DEFAULT_SEED,
        steps: DEFAULT_STEPS,
    };
    while let Some(argument) = arguments.next() {
        if argument == "--help" || argument == "-h" {
            return Ok(Command::Help);
        }
        options.set(&argument, &mut arguments)?;
    }
    Ok(Command::Generate(options.into_args()?))
}

fn evaluate(lab: &Lab, seed: u64) -> Result<Metrics, Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let horizons = [1, 4, 8, 16, 24];
    let mut sums = [(0.0_f64, 0.0_f64, 0_u64); 5];
    let mut sign_accuracy = SignAccuracy::default();
    for episode in 0..HELD_OUT_EPISODES {
        let start = [
            rng.random_range(-0.8 * AXES[0].travel..=0.8 * AXES[0].travel),
            rng.random_range(-0.8 * AXES[1].travel..=0.8 * AXES[1].travel),
            rng.random_range(-0.5_f32..=0.5_f32),
            rng.random_range(-0.5_f32..=0.5_f32),
        ];
        let command = [
            if episode % 2 == 0 { 0.8 } else { -0.8 },
            if episode % 3 == 0 { -0.8 } else { 0.8 },
        ];
        let response = world_model_web::block_on(lab.forecast(ForecastRequest {
            schema: world_model_web::PROTOCOL_SCHEMA,
            seed: episode as u32,
            start,
            horizon: 24,
            command,
            payload: rng.random_range(0.0_f32..=2.0_f32),
        }))?;
        let coast = &response.branches[0];
        let command_branch = &response.branches[1];
        for (index, horizon) in horizons.into_iter().enumerate() {
            let prediction = command_branch.predicted[horizon];
            let truth = command_branch.truth[horizon];
            let (model_error, persistence_error, position_count) =
                position_squared_errors(prediction, truth, start);
            sums[index].0 += model_error;
            sums[index].1 += persistence_error;
            sums[index].2 += position_count;
        }
        let predicted_delta = command_branch.predicted[4];
        let coast_delta = coast.predicted[4];
        let true_delta = command_branch.truth[4];
        let coast_truth = coast.truth[4];
        sign_accuracy.observe(predicted_delta, coast_delta, true_delta, coast_truth);
    }
    let horizon_metrics = horizons
        .into_iter()
        .enumerate()
        .map(|(index, horizon)| {
            let (error, persistence, count) = sums[index];
            let rmse = (error / count as f64).sqrt() as f32;
            let persistence_rmse = (persistence / count as f64).sqrt() as f32;
            HorizonMetric {
                horizon,
                rmse,
                persistence_rmse,
                relative_improvement: 1.0 - rmse / persistence_rmse,
            }
        })
        .collect();
    Ok(Metrics {
        held_out_episodes: HELD_OUT_EPISODES,
        seed,
        horizons: horizon_metrics,
        action_response_sign_accuracy_h4: sign_accuracy.accuracy(),
        action_response_sign_matches_h4: sign_accuracy.matches,
        action_response_sign_cases_h4: sign_accuracy.cases,
        action_response_expected_cases_h4: HELD_OUT_EPISODES * 2,
    })
}

fn position_squared_errors(
    prediction: [f32; 4],
    truth: [f32; 4],
    initial: [f32; 4],
) -> (f64, f64, u64) {
    let mut model_error = 0.0_f64;
    let mut persistence_error = 0.0_f64;
    for column in 0..2 {
        let difference = f64::from(prediction[column] - truth[column]);
        model_error += difference * difference;
        let persistence_difference = f64::from(initial[column] - truth[column]);
        persistence_error += persistence_difference * persistence_difference;
    }
    (model_error, persistence_error, 2)
}

#[derive(Default)]
struct SignAccuracy {
    matches: usize,
    cases: usize,
}

impl SignAccuracy {
    fn observe(
        &mut self,
        predicted_command: [f32; 4],
        predicted_coast: [f32; 4],
        truth_command: [f32; 4],
        truth_coast: [f32; 4],
    ) {
        for column in 0..2 {
            let expected_change = truth_command[column] - truth_coast[column];
            if expected_change.abs() <= 1e-6 {
                continue;
            }
            self.cases += 1;
            let predicted_change = predicted_command[column] - predicted_coast[column];
            if predicted_change.abs() > 1e-6
                && predicted_change.signum() == expected_change.signum()
            {
                self.matches += 1;
            }
        }
    }

    fn accuracy(&self) -> f32 {
        self.matches as f32 / self.cases.max(1) as f32
    }
}

fn hex_digest(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes)?;
    fs::rename(temporary, path)?;
    Ok(())
}

#[cfg(test)]
mod metric_tests {
    use super::*;

    #[test]
    fn held_out_set_matches_the_committed_starter_evaluation() {
        // Persistence error and the expected-response count depend only on the simulator, so
        // an untrained lab must reproduce the committed starter's held-out set exactly.
        let lab = Lab::try_new(DEFAULT_SEED).expect("untrained lab");
        let metrics = evaluate(&lab, 5_207_652_400_416_586_914).expect("held-out evaluation");
        assert_eq!(metrics.held_out_episodes, HELD_OUT_EPISODES);
        assert_eq!(metrics.action_response_expected_cases_h4, 96);
        let persistence: Vec<_> = metrics
            .horizons
            .iter()
            .map(|metric| (metric.horizon, metric.persistence_rmse))
            .collect();
        assert_eq!(
            persistence,
            [
                (1, 0.015_580_657),
                (4, 0.100_872_54),
                (8, 0.244_347_2),
                (16, 0.466_123_64),
                (24, 0.564_051_4),
            ]
        );
        assert!(
            metrics
                .horizons
                .iter()
                .all(|metric| metric.rmse.is_finite())
        );
    }

    #[test]
    fn position_gate_ignores_velocity_errors() {
        let truth = [0.5, -0.25, 100.0, -100.0];
        let prediction = [0.5, -0.25, -100.0, 100.0];
        let initial = [0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            position_squared_errors(prediction, truth, initial),
            (0.0, 0.3125, 2)
        );
    }

    #[test]
    fn zero_action_prediction_counts_as_a_sign_mismatch() {
        let mut score = SignAccuracy::default();
        score.observe(
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.1, -0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(score.cases, 2);
        assert_eq!(score.matches, 0);
        assert_eq!(score.accuracy(), 0.0);
    }

    #[test]
    fn response_denominator_omits_only_zero_simulator_effects() {
        let mut score = SignAccuracy::default();
        score.observe(
            [0.2, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(score.cases, 1);
        assert_eq!(score.matches, 1);
    }
}

#[cfg(test)]
mod generator_tests {
    use std::num::ParseIntError;

    use serde_json::{Map, Value};

    use super::*;

    const ARTIFACT_NAMES: [&str; 4] = [
        "manifest.json",
        "weights.bin",
        "trainer.json",
        "optimizer.bin",
    ];

    /// The fields of the committed starter's `provenance.json` that the tests feed back in.
    #[derive(serde::Deserialize)]
    struct CommittedProvenance {
        training_seed: u64,
        held_out: Metrics,
        artifacts: Vec<CommittedArtifact>,
    }

    #[derive(serde::Deserialize)]
    struct CommittedArtifact {
        path: String,
        bytes: usize,
        sha256: String,
    }

    /// A fresh directory under the system temporary directory, removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "syntheticgantry-test-{name}-{}",
                std::process::id()
            ));
            if path.exists() {
                fs::remove_dir_all(&path).expect("stale scratch directory is removable");
            }
            fs::create_dir_all(&path).expect("scratch directory is creatable");
            Self(path)
        }

        fn remove(self) {
            fs::remove_dir_all(&self.0).expect("scratch directory is removable");
            assert!(!self.0.exists());
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            // Best effort after a failed assertion; passing tests call `remove`, which checks.
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn arguments(values: &[&str]) -> impl Iterator<Item = String> {
        values
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>()
            .into_iter()
    }

    fn generation(values: &[&str]) -> Args {
        match parse_args(arguments(values)).expect("arguments are accepted") {
            Command::Generate(args) => args,
            Command::Help => panic!("arguments request help"),
        }
    }

    fn rejection(values: &[&str]) -> Box<dyn std::error::Error> {
        parse_args(arguments(values)).expect_err("arguments are rejected")
    }

    fn file_names(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(directory)
            .expect("directory is readable")
            .map(|entry| {
                entry
                    .expect("directory entry is readable")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    /// Index of the first byte at which two artifacts differ. Asserting on it keeps a failure
    /// short, where `assert_eq!` on the artifacts would print them whole.
    fn first_difference(left: &[u8], right: &[u8]) -> Option<usize> {
        if left == right {
            return None;
        }
        let shared = left.len().min(right.len());
        Some(
            (0..shared)
                .find(|&index| left[index] != right[index])
                .unwrap_or(shared),
        )
    }

    /// One entry of the `artifacts` array as the pretty-printed provenance lays it out.
    fn artifact_block(path: &str, bytes: usize, sha256: &str) -> String {
        format!(
            "    {{\n      \"path\": \"{path}\",\n      \"bytes\": {bytes},\n      \"sha256\": \"{sha256}\"\n    }}"
        )
    }

    fn json(text: &[u8]) -> Value {
        serde_json::from_slice(text).expect("valid JSON")
    }

    fn starter_file(name: &str) -> Vec<u8> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("startermodel")
            .join(name);
        fs::read(path).expect("committed starter artifact is readable")
    }

    fn starter_text(name: &str) -> String {
        String::from_utf8(starter_file(name)).expect("committed starter manifest is UTF-8")
    }

    fn starter_lab(seed: u64) -> Lab {
        let mut lab = Lab::try_new(seed).expect("lab");
        lab.load_starter(
            starter_text("manifest.json"),
            starter_file("weights.bin"),
            starter_text("trainer.json"),
            starter_file("optimizer.bin"),
        )
        .expect("committed starter loads");
        lab
    }

    /// Metrics that meet each threshold exactly; horizons after the third are not checked.
    fn boundary_metrics() -> Metrics {
        Metrics {
            held_out_episodes: HELD_OUT_EPISODES,
            seed: 9,
            horizons: [(1, 0.15), (4, 0.15), (8, 0.15), (16, -1.0), (24, -1.0)]
                .into_iter()
                .map(|(horizon, relative_improvement)| HorizonMetric {
                    horizon,
                    rmse: 0.5,
                    persistence_rmse: 1.0,
                    relative_improvement,
                })
                .collect(),
            action_response_sign_accuracy_h4: 0.95,
            action_response_sign_matches_h4: 92,
            action_response_sign_cases_h4: 96,
            action_response_expected_cases_h4: 96,
        }
    }

    /// Metrics whose floats are exact in binary, which keeps the expected lines short: `json!`
    /// widens `f32` to `f64` and prints any other value with its `f64` digits.
    fn dyadic_metrics() -> Metrics {
        Metrics {
            held_out_episodes: HELD_OUT_EPISODES,
            seed: 9,
            horizons: vec![HorizonMetric {
                horizon: 1,
                rmse: 0.25,
                persistence_rmse: 0.5,
                relative_improvement: 0.5,
            }],
            action_response_sign_accuracy_h4: 1.0,
            action_response_sign_matches_h4: 96,
            action_response_sign_cases_h4: 96,
            action_response_expected_cases_h4: 96,
        }
    }

    const DYADIC_METRICS_JSON: &str = concat!(
        r#"{"action_response_expected_cases_h4":96,"action_response_sign_accuracy_h4":1.0,"#,
        r#""action_response_sign_cases_h4":96,"action_response_sign_matches_h4":96,"#,
        r#""held_out_episodes":48,"horizons":[{"horizon":1,"persistence_rmse":0.5,"#,
        r#""relative_improvement":0.5,"rmse":0.25}],"seed":9}"#,
    );

    fn gate_failure(metrics: &Metrics) -> String {
        check_gates(metrics)
            .expect_err("metrics should fail")
            .to_string()
    }

    #[test]
    fn parse_args_applies_defaults_and_overrides() {
        assert_eq!(
            generation(&["--output", "out"]),
            Args {
                output: PathBuf::from("out"),
                seed: DEFAULT_SEED,
                steps: DEFAULT_STEPS,
            }
        );
        assert_eq!(
            generation(&["--steps", "2000", "--seed", "7", "--output", "a/b"]),
            Args {
                output: PathBuf::from("a/b"),
                seed: 7,
                steps: 2_000,
            }
        );
        assert_eq!(generation(&["--output", "out", "--steps", "1"]).steps, 1);
        let repeated = generation(&[
            "--output", "first", "--seed", "1", "--output", "second", "--seed", "2",
        ]);
        assert_eq!(repeated.output, PathBuf::from("second"));
        assert_eq!(repeated.seed, 2);
        assert_eq!(
            generation(&["--seed", "18446744073709551615", "--output", "out"]).seed,
            u64::MAX
        );
    }

    #[test]
    fn parse_args_requests_help_at_the_first_help_flag() {
        for values in [
            &["--help"][..],
            &["-h"],
            &["--output", "out", "-h"],
            &["--help", "--bogus"],
            &["-h", "--steps", "0"],
        ] {
            assert_eq!(
                parse_args(arguments(values)).expect("help is accepted"),
                Command::Help,
                "{values:?}"
            );
        }
        assert_eq!(
            rejection(&["--bogus", "--help"]).to_string(),
            "unknown argument: --bogus"
        );
        assert_eq!(
            rejection(&["--seed", "--help"]).to_string(),
            "invalid digit found in string"
        );
    }

    #[test]
    fn parse_args_reports_exact_errors() {
        for (values, message) in [
            (&[][..], "--output DIR is required"),
            (&["--output"], "--output DIR is required"),
            (&["--output", "out", "--output"], "--output DIR is required"),
            (&["--steps", "0"], "--output DIR is required"),
            (&["--seed"], "--seed needs a value"),
            (&["--output", "out", "--seed"], "--seed needs a value"),
            (&["--steps"], "--steps needs a value"),
            (&["--bogus"], "unknown argument: --bogus"),
            (&["--output", "out", "extra"], "unknown argument: extra"),
            (
                &["--output", "out", "--steps", "0"],
                "--steps must be within 1..=2000",
            ),
            (
                &["--steps", "2001", "--output", "out"],
                "--steps must be within 1..=2000",
            ),
        ] {
            let error = rejection(values);
            assert_eq!(error.to_string(), message, "{values:?}");
            // `main` reports the error through `Debug`, which quotes a message error.
            assert_eq!(format!("{error:?}"), format!("{message:?}"), "{values:?}");
        }
    }

    #[test]
    fn parse_args_reports_integer_parse_errors() {
        for (values, message) in [
            (&["--seed", "x"][..], "invalid digit found in string"),
            (&["--seed", "-1"], "invalid digit found in string"),
            (&["--steps", "1.5"], "invalid digit found in string"),
            (&["--steps", ""], "cannot parse integer from empty string"),
            (
                &["--seed", "18446744073709551616"],
                "number too large to fit in target type",
            ),
        ] {
            let error = rejection(values);
            assert_eq!(error.to_string(), message, "{values:?}");
            assert!(error.is::<ParseIntError>(), "{values:?}");
        }
    }

    #[test]
    fn gates_pass_on_their_thresholds() {
        assert!(check_gates(&boundary_metrics()).is_ok());
    }

    #[test]
    fn forecast_gate_rejects_each_of_the_first_three_horizons() {
        let mut metrics = boundary_metrics();
        metrics.horizons[0].relative_improvement = 0.125;
        assert_eq!(
            gate_failure(&metrics),
            concat!(
                "held-out forecast improvement below 15%: [",
                r#"{"horizon":1,"rmse":0.5,"persistence_rmse":1.0,"relative_improvement":0.125},"#,
                r#"{"horizon":4,"rmse":0.5,"persistence_rmse":1.0,"relative_improvement":0.15},"#,
                r#"{"horizon":8,"rmse":0.5,"persistence_rmse":1.0,"relative_improvement":0.15},"#,
                r#"{"horizon":16,"rmse":0.5,"persistence_rmse":1.0,"relative_improvement":-1.0},"#,
                r#"{"horizon":24,"rmse":0.5,"persistence_rmse":1.0,"relative_improvement":-1.0}]"#,
            )
        );
        for index in 0..3 {
            let mut metrics = boundary_metrics();
            metrics.horizons[index].relative_improvement = 0.15_f32.next_down();
            let failure = gate_failure(&metrics);
            assert!(
                failure.starts_with("held-out forecast improvement below 15%: [{\"horizon\":1,"),
                "{failure}"
            );
            assert!(
                failure.contains("\"relative_improvement\":0.14999999}"),
                "{failure}"
            );
        }
    }

    #[test]
    fn case_gate_rejects_any_count_other_than_the_expected_one() {
        let mut metrics = boundary_metrics();
        metrics.action_response_sign_cases_h4 = 95;
        assert_eq!(
            gate_failure(&metrics),
            "held-out action responses: observed 95, expected 96"
        );
        metrics.action_response_sign_cases_h4 = 97;
        assert_eq!(
            gate_failure(&metrics),
            "held-out action responses: observed 97, expected 96"
        );
    }

    #[test]
    fn accuracy_gate_rejects_values_below_its_threshold() {
        let mut metrics = boundary_metrics();
        metrics.action_response_sign_accuracy_h4 = 0.95_f32.next_down();
        assert_eq!(
            gate_failure(&metrics),
            "held-out action accuracy 0.9499999 is below 0.95"
        );
        metrics.action_response_sign_accuracy_h4 = 91.0 / 96.0;
        assert_eq!(
            gate_failure(&metrics),
            "held-out action accuracy 0.9479167 is below 0.95"
        );
    }

    #[test]
    fn gates_report_the_first_failure_in_order() {
        let mut metrics = boundary_metrics();
        metrics.action_response_sign_accuracy_h4 = 0.0;
        metrics.action_response_sign_cases_h4 = 0;
        assert_eq!(
            gate_failure(&metrics),
            "held-out action responses: observed 0, expected 96"
        );
        metrics.horizons[2].relative_improvement = 0.0;
        assert!(gate_failure(&metrics).starts_with("held-out forecast improvement below 15%: "));
    }

    #[test]
    fn progress_is_reported_for_the_first_every_hundredth_and_the_last_update() {
        let reported: Vec<u64> = (1..=250)
            .filter(|update| reports_progress(*update, 250))
            .collect();
        assert_eq!(reported, [1, 100, 200, 250]);
        assert!(reports_progress(1, 1));
        assert!(!reports_progress(2, 1_200));
        assert!(!reports_progress(1_199, 1_200));
        assert!(reports_progress(1_200, 1_200));
    }

    #[test]
    fn output_lines_are_exact() {
        let report = TrainReport {
            trained: true,
            updates: 7,
            reconstruction_loss: 0.5,
            kl_loss: 0.1,
        };
        assert_eq!(
            progress_line(&report),
            r#"{"kl_loss":0.10000000149011612,"reconstruction_loss":0.5,"type":"progress","updates":7}"#
        );
        assert_eq!(
            evaluation_line(&dyadic_metrics()),
            format!(r#"{{"metrics":{DYADIC_METRICS_JSON},"type":"evaluation"}}"#)
        );
        let artifacts = [ArtifactDigest {
            path: "weights.bin",
            bytes: 3,
            sha256: "00ff".to_owned(),
        }];
        assert_eq!(
            success_line(Path::new("/tmp/out"), 1_200, &dyadic_metrics(), &artifacts),
            format!(
                concat!(
                    r#"{{"artifacts":[{{"bytes":3,"path":"weights.bin","sha256":"00ff"}}],"#,
                    r#""held_out":{},"marker":"SYNTHETIC_GANTRY_STARTER_READY","#,
                    r#""output":"/tmp/out","type":"success","updates":1200}}"#,
                ),
                DYADIC_METRICS_JSON
            )
        );
    }

    #[test]
    fn train_runs_every_update_and_emits_first_and_last_progress() {
        let mut lab = Lab::try_new(7).expect("lab");
        let mut lines = Vec::new();
        train(&mut lab, 3, &mut |line| lines.push(json(line.as_bytes()))).expect("training");
        assert_eq!(lab.fitter().fit_steps(), 3);
        let updates: Vec<_> = lines.iter().map(|line| line["updates"].as_u64()).collect();
        assert_eq!(updates, [Some(1), Some(3)]);
        for line in &lines {
            assert_eq!(line["type"], "progress");
            assert!(
                line["reconstruction_loss"]
                    .as_f64()
                    .is_some_and(f64::is_finite)
            );
            assert!(line["kl_loss"].as_f64().is_some_and(f64::is_finite));
            assert_eq!(line.as_object().map(Map::len), Some(4));
        }
    }

    #[test]
    fn replay_and_roundtrip_hold_before_and_after_training() {
        let mut lab = Lab::try_new(7).expect("lab");
        for steps in 0..2 {
            train(&mut lab, steps, &mut |_| {}).expect("training");
            let (inference, trainer) =
                verify_replay_and_snapshot(&lab, 7).expect("replay and roundtrip hold");
            let (saved_inference, saved_trainer) =
                lab.fitter().save_trainer(None).expect("trainer saves");
            assert_eq!(inference.manifest_json(), saved_inference.manifest_json());
            assert_eq!(
                first_difference(inference.weights(), saved_inference.weights()),
                None
            );
            assert_eq!(trainer.manifest_json(), saved_trainer.manifest_json());
            assert_eq!(
                first_difference(trainer.optimizer_bytes(), saved_trainer.optimizer_bytes()),
                None
            );
            assert_eq!(
                json(trainer.manifest_json().as_bytes())["progress"]["fit_steps"],
                steps
            );
        }
    }

    #[test]
    fn forecast_mismatch_reports_the_given_message() {
        let lab = Lab::try_new(7).expect("lab");
        let request = replay_request();
        let expected = world_model_web::block_on(lab.forecast(request.clone())).expect("forecast");
        assert!(require_forecast(&lab, &request, &expected, "changed").is_ok());
        let mut other = expected.clone();
        other.branches[1].predicted[8][0] += 1.0;
        let error = require_forecast(&lab, &request, &other, "changed")
            .expect_err("a different forecast is rejected");
        assert_eq!(format!("{error:?}"), "\"changed\"");
    }

    #[test]
    fn digests_are_lowercase_hex() {
        assert_eq!(hex_digest(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
        assert_eq!(
            hex_digest(Sha256::digest(b"abc").as_slice()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn artifacts_and_provenance_describe_the_given_checkpoints() {
        let lab = Lab::try_new(7).expect("lab");
        let (inference, trainer) = lab.fitter().save_trainer(None).expect("trainer saves");
        let scratch = Scratch::new("artifacts");
        let provenance = write_artifacts(
            &scratch.0,
            &lab,
            7,
            &inference,
            &trainer,
            boundary_metrics(),
        )
        .expect("artifacts are written");

        // No temporary file survives the atomic writes.
        assert_eq!(
            file_names(&scratch.0),
            [
                "manifest.json",
                "optimizer.bin",
                "provenance.json",
                "trainer.json",
                "weights.bin"
            ]
        );
        let expected = [
            inference.manifest_json().as_bytes(),
            inference.weights(),
            trainer.manifest_json().as_bytes(),
            trainer.optimizer_bytes(),
        ];
        assert_eq!(provenance.artifacts.len(), ARTIFACT_NAMES.len());
        let artifacts = ARTIFACT_NAMES
            .iter()
            .zip(expected)
            .zip(&provenance.artifacts);
        for ((name, bytes), digest) in artifacts {
            let written = fs::read(scratch.0.join(name)).expect("artifact is readable");
            assert_eq!(first_difference(&written, bytes), None, "{name}");
            assert_eq!(digest.path, *name);
            assert_eq!(digest.bytes, written.len(), "{name}");
            assert_eq!(
                digest.sha256,
                hex_digest(Sha256::digest(&written).as_slice()),
                "{name}"
            );
        }

        let written =
            fs::read_to_string(scratch.0.join("provenance.json")).expect("provenance is readable");
        assert_eq!(
            written,
            serde_json::to_string_pretty(&provenance).expect("provenance serializes")
        );
        let document = json(written.as_bytes());
        assert_eq!(document["schema"], 1);
        assert_eq!(document["training_seed"], 7);
        assert_eq!(document["training_updates"], 0);
        assert_eq!(document["held_out"]["seed"], 9);
        assert_eq!(document["artifacts"][3]["path"], "optimizer.bin");
        assert_eq!(
            document["artifacts"][3]["bytes"],
            trainer.optimizer_bytes().len()
        );
        scratch.remove();
    }

    #[test]
    fn artifacts_fail_without_their_directory() {
        let lab = Lab::try_new(7).expect("lab");
        let (inference, trainer) = lab.fitter().save_trainer(None).expect("trainer saves");
        let scratch = Scratch::new("missing");
        let missing = scratch.0.join("missing");
        let error = write_artifacts(&missing, &lab, 7, &inference, &trainer, boundary_metrics())
            .err()
            .expect("a missing directory is an error");
        let kind = error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind);
        assert_eq!(kind, Some(std::io::ErrorKind::NotFound));
        assert!(!missing.exists());
        scratch.remove();
    }

    #[test]
    fn committed_starter_reproduces_its_provenance_text() {
        let committed_text = starter_text("provenance.json");
        let committed: CommittedProvenance = serde_json::from_str(&committed_text)
            .expect("committed provenance has the generator's fields");
        let seed = committed.training_seed;
        let lab = starter_lab(seed);
        let (inference, trainer) =
            verify_replay_and_snapshot(&lab, seed).expect("replay and roundtrip hold");
        let scratch = Scratch::new("starter");
        let provenance = write_artifacts(
            &scratch.0,
            &lab,
            seed,
            &inference,
            &trainer,
            committed.held_out,
        )
        .expect("artifacts are written");

        // A restored model carries a new process-local revision, which changes both manifests,
        // and re-saving its optimizer pack changes that pack's bytes and sometimes its length.
        // The weights and every other byte of the provenance must match the committed starter.
        let weights = fs::read(scratch.0.join("weights.bin")).expect("weights are readable");
        assert_eq!(
            first_difference(&weights, &starter_file("weights.bin")),
            None
        );
        assert_eq!(provenance.artifacts[1].path, "weights.bin");
        assert_eq!(
            provenance.artifacts[1].sha256,
            committed.artifacts[1].sha256
        );
        assert_eq!(provenance.artifacts.len(), committed.artifacts.len());
        let mut expected = committed_text;
        for (written, original) in provenance.artifacts.iter().zip(&committed.artifacts) {
            let block = artifact_block(&original.path, original.bytes, &original.sha256);
            assert_eq!(expected.matches(&block).count(), 1, "{}", original.path);
            expected = expected.replace(
                &block,
                &artifact_block(written.path, written.bytes, &written.sha256),
            );
        }
        assert_eq!(
            fs::read_to_string(scratch.0.join("provenance.json")).expect("provenance is readable"),
            expected
        );
        scratch.remove();
    }

    #[test]
    fn committed_starter_passes_the_gates_and_is_published() {
        let committed = json(&starter_file("provenance.json"));
        let seed = committed["training_seed"]
            .as_u64()
            .expect("committed training seed");
        let lab = starter_lab(seed);
        let scratch = Scratch::new("publish");
        let mut lines = Vec::new();
        publish(&lab, seed, &scratch.0, &mut |line| {
            lines.push(json(line.as_bytes()));
        })
        .expect("the committed starter meets the thresholds");

        assert_eq!(lines.len(), 2);
        let (evaluation, success) = (&lines[0], &lines[1]);
        assert_eq!(evaluation["type"], "evaluation");
        assert_eq!(evaluation["metrics"]["seed"], committed["held_out"]["seed"]);
        assert_eq!(success["type"], "success");
        assert_eq!(success["marker"], "SYNTHETIC_GANTRY_STARTER_READY");
        assert_eq!(success["output"].as_str().map(Path::new), Some(&*scratch.0));
        assert_eq!(success["updates"], committed["training_updates"]);
        assert_eq!(success["held_out"], evaluation["metrics"]);
        let written = json(&fs::read(scratch.0.join("provenance.json")).expect("provenance"));
        assert_eq!(success["artifacts"], written["artifacts"]);
        assert_eq!(written["model_config"], committed["model_config"]);
        assert_eq!(written["training_updates"], committed["training_updates"]);
        for (index, name) in ARTIFACT_NAMES.into_iter().enumerate() {
            let artifact = fs::read(scratch.0.join(name)).expect("artifact is readable");
            assert_eq!(written["artifacts"][index]["path"], name);
            assert_eq!(written["artifacts"][index]["bytes"], artifact.len());
        }
        // Only the weights survive a restore and save byte for byte.
        assert_eq!(written["artifacts"][1], committed["artifacts"][1]);
        scratch.remove();
    }

    #[test]
    fn run_emits_usage_for_help() {
        let mut lines = Vec::new();
        run(arguments(&["--help"]), &mut |line| {
            lines.push(line.to_owned());
        })
        .expect("help succeeds");
        assert_eq!(
            lines,
            ["syntheticgantry --output DIR [--seed N] [--steps N]"]
        );
    }

    #[test]
    fn run_rejects_bad_arguments_before_any_output() {
        let mut lines = Vec::new();
        let error = run(arguments(&["--steps", "5"]), &mut |line| {
            lines.push(line.to_owned());
        })
        .expect_err("a missing output directory is rejected");
        assert_eq!(error.to_string(), "--output DIR is required");
        assert_eq!(lines, Vec::<String>::new());
    }

    #[test]
    fn run_stops_at_the_gates_before_writing_artifacts() {
        let scratch = Scratch::new("run");
        let output = scratch.0.join("nested").join("starter");
        let output_text = output.to_str().expect("temporary path is UTF-8");
        let mut lines = Vec::new();
        let error = run(
            arguments(&["--output", output_text, "--seed", "7", "--steps", "1"]),
            &mut |line| lines.push(json(line.as_bytes())),
        )
        .expect_err("one update should miss the forecast target");
        assert!(
            error
                .to_string()
                .starts_with("held-out forecast improvement below 15%: [{\"horizon\":1,"),
            "{error}"
        );
        let kinds: Vec<_> = lines.iter().map(|line| line["type"].as_str()).collect();
        assert_eq!(kinds, [Some("progress"), Some("evaluation")]);
        assert_eq!(lines[0]["updates"], 1);
        assert_eq!(lines[1]["metrics"]["seed"], 7 + 0x4845_4c44_4f55_5400_u64);
        assert!(output.is_dir());
        assert_eq!(file_names(&output), Vec::<String>::new());
        scratch.remove();
    }
}

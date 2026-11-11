use std::fs;
use std::path::{Path, PathBuf};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use world_model_web::AXES;
use world_model_web::engine::{ForecastRequest, Lab};

const DEFAULT_SEED: u64 = 20_261_026;
const DEFAULT_STEPS: u64 = 1_200;
const HELD_OUT_EPISODES: usize = 48;

#[derive(Serialize)]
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
    let args = parse_args()?;
    fs::create_dir_all(&args.output)?;
    let mut lab = Lab::with_seed(args.seed)?;
    for update in 1..=args.steps {
        let report = lab.train_step_sync()?;
        if update == 1 || update % 100 == 0 || update == args.steps {
            println!(
                "{}",
                serde_json::json!({
                    "type": "progress",
                    "updates": report.updates,
                    "reconstruction_loss": report.reconstruction_loss,
                    "kl_loss": report.kl_loss
                })
            );
        }
    }

    let (inference, trainer) = verify_replay_and_snapshot(&lab, args.seed)?;
    let held_out = evaluate(&lab, args.seed.wrapping_add(0x4845_4c44_4f55_5400))?;
    println!(
        "{}",
        serde_json::json!({"type": "evaluation", "metrics": &held_out})
    );
    if held_out
        .horizons
        .iter()
        .take(3)
        .any(|metric| metric.relative_improvement < 0.15)
    {
        return Err(format!(
            "held-out forecast gate failed: {}",
            serde_json::to_string(&held_out.horizons)?
        )
        .into());
    }
    if held_out.action_response_sign_cases_h4 != held_out.action_response_expected_cases_h4 {
        return Err(format!(
            "held-out action response gate had insufficient cases: observed {} of {}",
            held_out.action_response_sign_cases_h4, held_out.action_response_expected_cases_h4
        )
        .into());
    }
    if held_out.action_response_sign_accuracy_h4 < 0.95 {
        return Err(format!(
            "held-out action response gate failed: {:.3}",
            held_out.action_response_sign_accuracy_h4
        )
        .into());
    }

    let inference_manifest = inference.manifest_json().as_bytes();
    let weights = inference.weights();
    let trainer_manifest = trainer.manifest_json().as_bytes();
    let optimizer = trainer.optimizer_bytes();
    let outputs = [
        ("manifest.json", inference_manifest),
        ("weights.bin", weights),
        ("trainer.json", trainer_manifest),
        ("optimizer.bin", optimizer),
    ];
    for (name, bytes) in outputs {
        write_atomic(&args.output.join(name), bytes)?;
    }
    let digests = outputs
        .iter()
        .map(|(name, bytes)| ArtifactDigest {
            path: artifact_name(name),
            bytes: bytes.len(),
            sha256: hex_digest(Sha256::digest(bytes).as_slice()),
        })
        .collect();
    let provenance = Provenance {
        schema: 1,
        generator: "world_model_web::training_data::generate_batch",
        generator_version: 3,
        training_seed: args.seed,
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
        &args.output.join("provenance.json"),
        &serde_json::to_vec_pretty(&provenance)?,
    )?;
    println!(
        "{}",
        serde_json::json!({
            "type": "success",
            "marker": "SYNTHETIC_GANTRY_STARTER_READY",
            "output": args.output,
            "updates": lab.fitter().fit_steps(),
            "held_out": provenance.held_out,
            "artifacts": provenance.artifacts
        })
    );
    Ok(())
}

fn verify_replay_and_snapshot(
    lab: &Lab,
    seed: u64,
) -> Result<
    (
        world_model::snapshot::Checkpoint,
        world_model::snapshot::TrainerCheckpoint,
    ),
    Box<dyn std::error::Error>,
> {
    let request = ForecastRequest {
        schema: world_model_web::PROTOCOL_SCHEMA,
        seed: 741,
        start: [0.25, -0.15, 0.2, -0.1],
        horizon: 8,
        command: [0.75, -0.5],
        payload: 0.8,
    };
    let first = world_model_web::block_on(lab.forecast(request.clone()))?;
    let replay = world_model_web::block_on(lab.forecast(request.clone()))?;
    if first != replay {
        return Err("same-seed forecast replay changed outputs".into());
    }
    let (inference, trainer) = lab.fitter().save_trainer(None)?;
    let mut restored = Lab::with_seed(seed)?;
    restored.load_starter(
        inference.manifest_json().to_owned(),
        inference.weights().to_vec(),
        trainer.manifest_json().to_owned(),
        trainer.optimizer_bytes().to_vec(),
    )?;
    let loaded = world_model_web::block_on(restored.forecast(request))?;
    if first != loaded {
        return Err("inference/trainer checkpoint roundtrip changed outputs".into());
    }
    Ok((inference, trainer))
}

struct Args {
    output: PathBuf,
    seed: u64,
    steps: u64,
}

fn parse_args() -> Result<Args, Box<dyn std::error::Error>> {
    let mut output = None;
    let mut seed = DEFAULT_SEED;
    let mut steps = DEFAULT_STEPS;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" => output = args.next().map(PathBuf::from),
            "--seed" => seed = args.next().ok_or("--seed needs a value")?.parse()?,
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
            "--help" | "-h" => {
                println!("syntheticgantry --output DIR [--seed N] [--steps N]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }
    let output = output.ok_or("--output DIR is required")?;
    if steps == 0 || steps > world_model_web::engine::MAX_TRAIN_UPDATES {
        return Err("--steps must be within 1..=2000".into());
    }
    Ok(Args {
        output,
        seed,
        steps,
    })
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

fn artifact_name(name: &str) -> &'static str {
    match name {
        "manifest.json" => "manifest.json",
        "weights.bin" => "weights.bin",
        "trainer.json" => "trainer.json",
        "optimizer.bin" => "optimizer.bin",
        _ => unreachable!("only declared artifact names are hashed"),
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
        let lab = Lab::with_seed(DEFAULT_SEED).expect("untrained lab");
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

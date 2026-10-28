//! Bounded forecast and training API shared by native tools and the browser worker.

use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use world_model::dynamics::{Fitter, Init, Noise, NoiseKey, Objective, Recipe, StreamId};

use crate::PROTOCOL_SCHEMA;
use crate::simulator::{
    ACTION_LIMIT, GliderState, POSITION_LIMIT, VELOCITY_LIMIT, step as simulator_step,
};
use crate::training_data::{autodiff_device, generate_batch, training_config};

pub const MAX_REQUEST_BYTES: usize = 16 * 1024;
pub const MAX_TRAIN_UPDATES: u64 = 2_000;
pub const STARTER_WEIGHTS_LIMIT_BYTES: usize = 16 * 1024 * 1024;
pub const STARTER_OPTIMIZER_LIMIT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ForecastRequest {
    pub schema: u32,
    pub seed: u32,
    pub start: [f32; 4],
    pub horizon: usize,
    pub thrust: [f32; 2],
    pub drag: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LabDescription {
    pub backend: &'static str,
    pub trained: bool,
    pub updates: u64,
    pub model: ModelDescription,
    pub simulator: SimulatorDescription,
    pub history_observations: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelDescription {
    pub family: &'static str,
    pub hidden: usize,
    pub latent: usize,
    pub observation_dim: usize,
    pub observation_features: [&'static str; 3],
    pub action_dim: usize,
    pub action_features: [&'static str; 1],
    pub trained: bool,
    pub updates: u64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SimulatorDescription {
    pub position_step: f32,
    pub force_scale: f32,
    pub drag_default: f32,
    pub position_limit: f32,
    pub velocity_limit: f32,
    pub action_limit: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ForecastResponse {
    pub schema: u32,
    pub backend: &'static str,
    pub trained: bool,
    pub updates: u64,
    pub horizon: usize,
    pub seed: u32,
    pub history: Vec<[f32; 4]>,
    pub initial: [f32; 4],
    pub branches: Vec<ForecastBranch>,
    pub model: ModelDescription,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ForecastBranch {
    pub id: &'static str,
    pub actions: Vec<[f32; 2]>,
    pub predicted: Vec<[f32; 4]>,
    pub truth: Vec<[f32; 4]>,
    pub error: Vec<f32>,
    pub rmse: f32,
    pub persistence_rmse: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TrainReport {
    pub trained: bool,
    pub updates: u64,
    pub reconstruction_loss: f32,
    pub kl_loss: f32,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn protocol_schema() -> u32 {
    crate::PROTOCOL_SCHEMA
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct Lab {
    seed: u64,
    fitter: Fitter,
    config: world_model::dynamics::ResolvedConfig,
    device: Device,
}

impl std::fmt::Debug for Lab {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Lab")
            .field("seed", &self.seed)
            .field("updates", &self.fitter.fit_steps())
            .finish_non_exhaustive()
    }
}

fn recipe() -> Result<Recipe, Box<dyn std::error::Error>> {
    Ok(
        Recipe::controlled_reconstruction_kl_v1(Objective::new(0.1, 1.0, 0.2)?)
            .with_reconstruction_weight(1.0)?
            .with_learning_rate(1e-3)?,
    )
}

impl Lab {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(seed: u32) -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_seed(u64::from(seed))
    }

    pub fn with_seed(seed: u64) -> Result<Self, Box<dyn std::error::Error>> {
        let config = training_config()?;
        let device = autodiff_device();
        let fitter = Fitter::new_with_init(
            config.clone(),
            recipe()?,
            &device,
            Init::Keyed(NoiseKey::new(seed)),
        )?;
        Ok(Self {
            seed,
            fitter,
            config,
            device,
        })
    }

    pub fn describe_value(&self) -> LabDescription {
        let model = self.model_description();
        LabDescription {
            backend: "flex",
            trained: self.fitter.fit_steps() > 0,
            updates: self.fitter.fit_steps(),
            model,
            simulator: SimulatorDescription {
                position_step: 0.2,
                force_scale: 0.1,
                drag_default: 0.9,
                position_limit: POSITION_LIMIT,
                velocity_limit: VELOCITY_LIMIT,
                action_limit: ACTION_LIMIT,
            },
            history_observations: 1,
        }
    }

    fn model_description(&self) -> ModelDescription {
        ModelDescription {
            family: "dynamics",
            hidden: self.config.hidden(),
            latent: self.config.latent_dim(),
            observation_dim: self.config.obs_dim(),
            observation_features: ["relative position", "velocity", "drag"],
            action_dim: self.config.action_dim(),
            action_features: ["normalized force"],
            trained: self.fitter.fit_steps() > 0,
            updates: self.fitter.fit_steps(),
        }
    }

    pub fn describe_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.describe_value())
    }

    pub fn load_starter(
        &mut self,
        model_manifest: String,
        weights: Vec<u8>,
        trainer_manifest: String,
        optimizer: Vec<u8>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let limits = world_model::snapshot::SnapshotLimits::default()
            .with_max_weights_bytes(STARTER_WEIGHTS_LIMIT_BYTES)
            .with_max_optimizer_bytes(STARTER_OPTIMIZER_LIMIT_BYTES);
        let inference = world_model::snapshot::Checkpoint::from_parts_with_limits(
            model_manifest,
            weights,
            limits,
        )?;
        let trainer = world_model::snapshot::TrainerCheckpoint::from_parts(
            trainer_manifest,
            optimizer,
            limits,
        )?;
        let (fitter, _rng) = Fitter::restore(
            self.config.clone(),
            recipe()?,
            &self.device,
            inference,
            trainer,
            limits,
        )?;
        self.fitter = fitter;
        Ok(())
    }

    pub async fn forecast_json(
        &self,
        request_json: &str,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let response = self.forecast(parse_request(request_json)?).await?;
        Ok(serde_json::to_string(&response)?)
    }

    pub async fn forecast(
        &self,
        request: ForecastRequest,
    ) -> Result<ForecastResponse, Box<dyn std::error::Error>> {
        validate_request(&request)?;
        let [x, y, vx, vy] = request.start;
        let axis_observations = vec![0.0, vx, request.drag, 0.0, vy, request.drag];
        let model = self.fitter.model();
        let carry = model.initial_carry(NonZeroUsize::new(2).expect("two axes"))?;
        let observation =
            Tensor::from_data(TensorData::new(axis_observations, [2, 3]), &self.device);
        let posterior = model.observe_mean_field(&carry, observation)?;
        let plans = branch_actions(&request);
        let mut branches = Vec::with_capacity(plans.len());
        for (id, actions) in plans {
            let tensor_actions = actions_to_tensor(&actions, &self.device);
            let predicted_observations = model
                .forecast_mean_field(&posterior, tensor_actions)?
                .future_observations
                .into_data_async()
                .await?
                .try_to_vec::<f32>()?;
            if predicted_observations
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err("dynamics model forecast contains a non-finite value".into());
            }
            let mut predicted = Vec::with_capacity(request.horizon + 1);
            predicted.push(request.start);
            for index in 0..request.horizon {
                let x_index = index * 3;
                let y_index = request.horizon * 3 + index * 3;
                predicted.push([
                    x + predicted_observations[x_index],
                    y + predicted_observations[y_index],
                    predicted_observations[x_index + 1],
                    predicted_observations[y_index + 1],
                ]);
            }
            let truth = simulate_truth(request.start, request.drag, &actions);
            let (error, rmse, persistence_rmse) = score_branch(&predicted, &truth);
            branches.push(ForecastBranch {
                id,
                actions,
                predicted,
                truth,
                error,
                rmse,
                persistence_rmse,
            });
        }
        Ok(ForecastResponse {
            schema: PROTOCOL_SCHEMA,
            backend: "flex",
            trained: self.fitter.fit_steps() > 0,
            updates: self.fitter.fit_steps(),
            horizon: request.horizon,
            seed: request.seed,
            history: vec![request.start],
            initial: request.start,
            branches,
            model: self.model_description(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn train_step_sync(&mut self) -> Result<TrainReport, Box<dyn std::error::Error>> {
        let next_update = self.next_update()?;
        let batch = generate_batch(self.seed ^ next_update.wrapping_mul(0x9e37_79b9_7f4a_7c15))?;
        let outcome = self.fitter.step_checked(
            &batch,
            Noise::Keyed {
                key: NoiseKey::new(self.seed),
                stream: StreamId::new(next_update),
            },
        )?;
        let loss = crate::block_on(outcome.loss_report())?;
        Ok(TrainReport {
            trained: true,
            updates: self.fitter.fit_steps(),
            reconstruction_loss: loss.reconstruction,
            kl_loss: loss.kl,
        })
    }

    pub async fn train_step_async(&mut self) -> Result<TrainReport, Box<dyn std::error::Error>> {
        let next_update = self.next_update()?;
        let batch = generate_batch(self.seed ^ next_update.wrapping_mul(0x9e37_79b9_7f4a_7c15))?;
        let outcome = self
            .fitter
            .step_checked_async(
                &batch,
                Noise::Keyed {
                    key: NoiseKey::new(self.seed),
                    stream: StreamId::new(next_update),
                },
            )
            .await?;
        let loss = outcome.loss_report().await?;
        Ok(TrainReport {
            trained: true,
            updates: self.fitter.fit_steps(),
            reconstruction_loss: loss.reconstruction,
            kl_loss: loss.kl,
        })
    }

    fn next_update(&self) -> Result<u64, &'static str> {
        let next = self
            .fitter
            .fit_steps()
            .checked_add(1)
            .ok_or("update counter overflow")?;
        if next > MAX_TRAIN_UPDATES {
            return Err("training update limit reached");
        }
        Ok(next)
    }

    pub fn fitter(&self) -> &Fitter {
        &self.fitter
    }
}

fn parse_request(request_json: &str) -> Result<ForecastRequest, Box<dyn std::error::Error>> {
    if request_json.len() > MAX_REQUEST_BYTES {
        return Err("forecast request exceeds byte limit".into());
    }
    Ok(serde_json::from_str(request_json)?)
}

pub fn validate_request(request: &ForecastRequest) -> Result<(), &'static str> {
    if request.schema != PROTOCOL_SCHEMA {
        return Err("unsupported forecast schema");
    }
    if !(1..=24).contains(&request.horizon) {
        return Err("horizon must be in 1..=24");
    }
    if request.start.iter().any(|value| !value.is_finite())
        || request.thrust.iter().any(|value| !value.is_finite())
        || !request.drag.is_finite()
    {
        return Err("forecast values must be finite");
    }
    if request.start[0].abs() > POSITION_LIMIT || request.start[1].abs() > POSITION_LIMIT {
        return Err("position exceeds simulator bounds");
    }
    if request.start[2].abs() > VELOCITY_LIMIT || request.start[3].abs() > VELOCITY_LIMIT {
        return Err("velocity exceeds simulator bounds");
    }
    if request
        .thrust
        .iter()
        .any(|value| value.abs() > ACTION_LIMIT)
    {
        return Err("thrust exceeds action bounds");
    }
    if !(0.75..=0.98).contains(&request.drag) {
        return Err("drag must be in 0.75..=0.98");
    }
    Ok(())
}

fn branch_actions(request: &ForecastRequest) -> [(&'static str, Vec<[f32; 2]>); 3] {
    let coast = vec![[0.0, 0.0]; request.horizon];
    let thrust = vec![request.thrust; request.horizon];
    let brake = (0..request.horizon)
        .map(|_| [brake_force(request.start[2]), brake_force(request.start[3])])
        .collect();
    [("coast", coast), ("thrust", thrust), ("brake", brake)]
}

fn brake_force(velocity: f32) -> f32 {
    -velocity.signum()
}

fn actions_to_tensor(actions: &[[f32; 2]], device: &burn::tensor::Device) -> Tensor<3> {
    let horizon = actions.len();
    let mut values = Vec::with_capacity(horizon * 2);
    for axis in 0..2 {
        for action in actions {
            values.push(action[axis]);
        }
    }
    Tensor::from_data(TensorData::new(values, [2, horizon, 1]), device)
}

fn simulate_truth(start: [f32; 4], drag: f32, actions: &[[f32; 2]]) -> Vec<[f32; 4]> {
    let mut x = GliderState {
        position: start[0],
        velocity: start[2],
    };
    let mut y = GliderState {
        position: start[1],
        velocity: start[3],
    };
    let mut rows = Vec::with_capacity(actions.len() + 1);
    rows.push(start);
    for [ax, ay] in actions {
        x = simulator_step(x, *ax, drag);
        y = simulator_step(y, *ay, drag);
        rows.push([x.position, y.position, x.velocity, y.velocity]);
    }
    rows
}

fn score_branch(predicted: &[[f32; 4]], truth: &[[f32; 4]]) -> (Vec<f32>, f32, f32) {
    let mut errors = Vec::with_capacity(predicted.len().saturating_sub(1));
    let mut squared_error = 0.0_f64;
    let mut persistence_squared_error = 0.0_f64;
    let initial = truth[0];
    let mut count = 0_u64;
    for (prediction, actual) in predicted.iter().zip(truth).skip(1) {
        let mut state_squared = 0.0_f32;
        for column in 0..4 {
            let difference = prediction[column] - actual[column];
            state_squared += difference * difference;
            squared_error += f64::from(difference * difference);
            let persistence_difference = initial[column] - actual[column];
            persistence_squared_error += f64::from(persistence_difference * persistence_difference);
            count += 1;
        }
        errors.push(state_squared.sqrt());
    }
    let denominator = count.max(1) as f64;
    (
        errors,
        (squared_error / denominator).sqrt() as f32,
        (persistence_squared_error / denominator).sqrt() as f32,
    )
}

#[cfg(target_arch = "wasm32")]
fn js_error(error: impl std::fmt::Display) -> wasm_bindgen::JsValue {
    wasm_bindgen::JsValue::from_str(&error.to_string())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Lab {
    #[wasm_bindgen::prelude::wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Result<Lab, wasm_bindgen::JsValue> {
        Lab::with_seed(u64::from(seed)).map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = describe)]
    pub fn wasm_describe(&self) -> Result<String, wasm_bindgen::JsValue> {
        self.describe_json().map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = forecast)]
    pub async fn wasm_forecast(
        &self,
        request_json: String,
    ) -> Result<String, wasm_bindgen::JsValue> {
        self.forecast_json(&request_json).await.map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = train_step)]
    pub async fn wasm_train_step(&mut self) -> Result<String, wasm_bindgen::JsValue> {
        let report = self.train_step_async().await.map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = load_starter)]
    pub fn wasm_load_starter(
        &mut self,
        model_manifest: String,
        weights: Vec<u8>,
        trainer_manifest: String,
        optimizer: Vec<u8>,
    ) -> Result<(), wasm_bindgen::JsValue> {
        self.load_starter(model_manifest, weights, trainer_manifest, optimizer)
            .map_err(js_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ForecastRequest {
        ForecastRequest {
            schema: PROTOCOL_SCHEMA,
            seed: 3,
            start: [0.1, -0.2, 0.3, -0.4],
            horizon: 8,
            thrust: [0.8, -0.6],
            drag: 0.9,
        }
    }

    #[test]
    fn forecast_request_enforces_schema_and_numeric_bounds() {
        assert!(validate_request(&request()).is_ok());
        let mut invalid = request();
        invalid.horizon = 25;
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.start[2] = f32::NAN;
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.thrust[0] = 1.01;
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.drag = 0.7;
        assert!(validate_request(&invalid).is_err());
    }

    #[test]
    fn simulator_uses_declared_inertial_transition() {
        let next = simulator_step(
            GliderState {
                position: 0.4,
                velocity: 0.5,
            },
            0.6,
            0.9,
        );
        assert!((next.velocity - 0.51).abs() < 1e-6);
        assert!((next.position - 0.502).abs() < 1e-6);
    }

    #[test]
    fn translating_start_shifts_positions_without_changing_learned_motion() {
        let lab = Lab::with_seed(57).expect("seeded dynamics model");
        let base_request = request();
        let mut translated_request = base_request.clone();
        let shift = [0.3, -0.25];
        translated_request.start[0] += shift[0];
        translated_request.start[1] += shift[1];

        let base = crate::block_on(lab.forecast(base_request)).expect("base forecast");
        let translated =
            crate::block_on(lab.forecast(translated_request)).expect("translated forecast");
        for (base_branch, translated_branch) in base.branches.iter().zip(&translated.branches) {
            assert_eq!(base_branch.actions, translated_branch.actions);
            for (base_row, translated_row) in base_branch
                .predicted
                .iter()
                .zip(&translated_branch.predicted)
            {
                assert!((translated_row[0] - base_row[0] - shift[0]).abs() < 1e-5);
                assert!((translated_row[1] - base_row[1] - shift[1]).abs() < 1e-5);
                assert!((translated_row[2] - base_row[2]).abs() < 1e-6);
                assert!((translated_row[3] - base_row[3]).abs() < 1e-6);
            }
            for (base_row, translated_row) in base_branch.truth.iter().zip(&translated_branch.truth)
            {
                assert!((translated_row[0] - base_row[0] - shift[0]).abs() < 1e-5);
                assert!((translated_row[1] - base_row[1] - shift[1]).abs() < 1e-5);
                assert!((translated_row[2] - base_row[2]).abs() < 1e-6);
                assert!((translated_row[3] - base_row[3]).abs() < 1e-6);
            }
        }
    }
}

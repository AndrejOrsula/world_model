//! Bounded forecast and training API shared by native tools and the browser worker.

#[cfg(target_arch = "wasm32")]
use std::fmt::Display;
use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsValue;
use world_model::dynamics::{
    Fitter, Init, Noise, NoiseKey, Objective, Recipe, ResolvedConfig, StreamId,
};
use world_model::snapshot::{Checkpoint, SnapshotLimits, TrainerCheckpoint};

use crate::simulator::{
    ACTION_LIMIT, AXES, AxisState, COULOMB_FRICTION, DAMPING, DT, MOTOR_FORCE, PAYLOAD_MAX,
    PAYLOAD_MIN, STICTION, VELOCITY_LIMIT,
};
use crate::training_data::{DISPLACEMENT_SCALE, OBS_DIM};
use crate::{PROTOCOL_SCHEMA, simulator, training_data};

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
    /// Normalized motor command per axis, held over the forecast.
    pub command: [f32; 2],
    /// Payload carried by the tool head, in kilograms.
    pub payload: f32,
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
    pub observation_features: [&'static str; OBS_DIM],
    pub action_dim: usize,
    pub action_features: [&'static str; 1],
    pub trained: bool,
    pub updates: u64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SimulatorDescription {
    pub plant: &'static str,
    pub control_period_s: f32,
    pub motor_force_n: f32,
    pub damping_n_s_per_m: f32,
    pub coulomb_friction_n: f32,
    pub stiction_n: f32,
    pub axes: [AxisDescription; 2],
    pub payload_kg: [f32; 2],
    pub velocity_limit_m_per_s: f32,
    pub action_limit: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct AxisDescription {
    pub name: &'static str,
    pub travel_m: f32,
    pub moving_mass_kg: f32,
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
    config: ResolvedConfig,
    device: Device,
}

impl Debug for Lab {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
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
    /// Creates an untrained lab whose model initialization is keyed by `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error when the training configuration, recipe or fitter cannot be built.
    pub fn try_new(seed: u64) -> Result<Self, Box<dyn std::error::Error>> {
        let config = training_data::training_config()?;
        let device = training_data::autodiff_device();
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
                plant: "xy cartesian gantry",
                control_period_s: DT,
                motor_force_n: MOTOR_FORCE,
                damping_n_s_per_m: DAMPING,
                coulomb_friction_n: COULOMB_FRICTION,
                stiction_n: STICTION,
                axes: AXES.map(|axis| AxisDescription {
                    name: axis.name,
                    travel_m: axis.travel,
                    moving_mass_kg: axis.mass,
                }),
                payload_kg: [PAYLOAD_MIN, PAYLOAD_MAX],
                velocity_limit_m_per_s: VELOCITY_LIMIT,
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
            observation_features: [
                "displacement from start (dm)",
                "velocity",
                "inverse moving mass",
                "travel limit (m)",
                "start position (travel)",
            ],
            action_dim: self.config.action_dim(),
            action_features: ["normalized motor command"],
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
        let limits = SnapshotLimits::default()
            .with_max_weights_bytes(STARTER_WEIGHTS_LIMIT_BYTES)
            .with_max_optimizer_bytes(STARTER_OPTIMIZER_LIMIT_BYTES);
        let inference = Checkpoint::from_parts_with_limits(model_manifest, weights, limits)?;
        let trainer = TrainerCheckpoint::from_parts(trainer_manifest, optimizer, limits)?;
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
        let axis_observations: Vec<f32> = start_states(request.start)
            .iter()
            .zip(AXES)
            .flat_map(|(state, axis)| {
                training_data::axis_observation(&axis, request.payload, state.position, *state)
            })
            .collect();
        let model = self.fitter.model();
        let carry = model.initial_carry(NonZeroUsize::new(2).expect("two axes"))?;
        let observation = Tensor::from_data(
            TensorData::new(axis_observations, [2, OBS_DIM]),
            &self.device,
        );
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
            let predicted = predicted_states(request.start, &predicted_observations);
            let truth = simulate_truth(request.start, request.payload, &actions);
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
        crate::block_on(self.train_step_async())
    }

    pub async fn train_step_async(&mut self) -> Result<TrainReport, Box<dyn std::error::Error>> {
        let next_update = self.next_update()?;
        let batch = training_data::generate_batch(
            self.seed ^ next_update.wrapping_mul(0x9e37_79b9_7f4a_7c15),
        )?;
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
    validate_request_form(request)?;
    validate_gantry_bounds(request)
}

/// Schema, horizon and finiteness: what any forecast request must satisfy.
fn validate_request_form(request: &ForecastRequest) -> Result<(), &'static str> {
    if request.schema != PROTOCOL_SCHEMA {
        return Err("unsupported forecast schema");
    }
    if !(1..=24).contains(&request.horizon) {
        return Err("horizon must be in 1..=24");
    }
    if request.start.iter().any(|value| !value.is_finite())
        || request.command.iter().any(|value| !value.is_finite())
        || !request.payload.is_finite()
    {
        return Err("forecast values must be finite");
    }
    Ok(())
}

/// The physical envelope of the gantry: travel, speed, motor command and payload.
fn validate_gantry_bounds(request: &ForecastRequest) -> Result<(), &'static str> {
    if request.start[0].abs() > AXES[0].travel || request.start[1].abs() > AXES[1].travel {
        return Err("position is outside the gantry travel");
    }
    if request.start[2].abs() > VELOCITY_LIMIT || request.start[3].abs() > VELOCITY_LIMIT {
        return Err("velocity exceeds simulator bounds");
    }
    if request
        .command
        .iter()
        .any(|value| value.abs() > ACTION_LIMIT)
    {
        return Err("motor command exceeds action bounds");
    }
    if !(PAYLOAD_MIN..=PAYLOAD_MAX).contains(&request.payload) {
        return Err("payload must be in 0..=2 kg");
    }
    Ok(())
}

/// Decodes the model's per-axis observations (x rows, then y rows) into gantry states,
/// adding each axis's predicted displacement back onto its measured start.
fn predicted_states(start: [f32; 4], observations: &[f32]) -> Vec<[f32; 4]> {
    let horizon = observations.len() / (2 * OBS_DIM);
    let (x_rows, y_rows) = observations.split_at(horizon * OBS_DIM);
    let (x_rows, y_rows) = (
        x_rows.as_chunks::<OBS_DIM>().0,
        y_rows.as_chunks::<OBS_DIM>().0,
    );
    let mut states = Vec::with_capacity(horizon + 1);
    states.push(start);
    for (x_row, y_row) in x_rows.iter().zip(y_rows) {
        states.push([
            start[0] + x_row[0] / DISPLACEMENT_SCALE,
            start[1] + y_row[0] / DISPLACEMENT_SCALE,
            x_row[1],
            y_row[1],
        ]);
    }
    states
}

fn branch_actions(request: &ForecastRequest) -> [(&'static str, Vec<[f32; 2]>); 3] {
    let coast = vec![[0.0, 0.0]; request.horizon];
    let command = vec![request.command; request.horizon];
    let brake = brake_actions(request.start, request.payload, request.horizon);
    [("coast", coast), ("command", command), ("brake", brake)]
}

/// The brake controller's commands as it runs on the plant: full reverse on each moving axis
/// while one more step would not reverse it, then release so friction finishes the stop.
fn brake_actions(start: [f32; 4], payload: f32, horizon: usize) -> Vec<[f32; 2]> {
    let mut states = start_states(start);
    (0..horizon)
        .map(|_| {
            let mut commands = [0.0; 2];
            for ((state, axis), command) in states.iter_mut().zip(&AXES).zip(&mut commands) {
                let reverse = -state.velocity.signum();
                let braked = simulator::step(axis, payload, *state, reverse);
                if braked.velocity * state.velocity > 0.0 {
                    *command = reverse;
                }
                *state = simulator::step(axis, payload, *state, *command);
            }
            commands
        })
        .collect()
}

fn actions_to_tensor(actions: &[[f32; 2]], device: &Device) -> Tensor<3> {
    let horizon = actions.len();
    let mut values = Vec::with_capacity(horizon * 2);
    for axis in 0..2 {
        for action in actions {
            values.push(action[axis]);
        }
    }
    Tensor::from_data(TensorData::new(values, [2, horizon, 1]), device)
}

/// Splits the `[x, y, vx, vy]` wire state into per-axis states in [`AXES`] order.
fn start_states(start: [f32; 4]) -> [AxisState; 2] {
    [0, 1].map(|axis| AxisState {
        position: start[axis],
        velocity: start[axis + 2],
    })
}

fn simulate_truth(start: [f32; 4], payload: f32, actions: &[[f32; 2]]) -> Vec<[f32; 4]> {
    let [mut x, mut y] = start_states(start);
    let mut rows = Vec::with_capacity(actions.len() + 1);
    rows.push(start);
    for [ax, ay] in actions {
        x = simulator::step(&AXES[0], payload, x, *ax);
        y = simulator::step(&AXES[1], payload, y, *ay);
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
fn js_error(error: impl Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Lab {
    #[wasm_bindgen::prelude::wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Result<Lab, JsValue> {
        Lab::try_new(u64::from(seed)).map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = describe)]
    pub fn wasm_describe(&self) -> Result<String, JsValue> {
        self.describe_json().map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = forecast)]
    pub async fn wasm_forecast(&self, request_json: String) -> Result<String, JsValue> {
        self.forecast_json(&request_json).await.map_err(js_error)
    }

    #[wasm_bindgen::prelude::wasm_bindgen(js_name = train_step)]
    pub async fn wasm_train_step(&mut self) -> Result<String, JsValue> {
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
    ) -> Result<(), JsValue> {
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
            command: [0.8, -0.6],
            payload: 0.5,
        }
    }

    #[test]
    fn forecast_request_enforces_schema_and_gantry_bounds() {
        assert!(validate_request(&request()).is_ok());
        let mut edge = request();
        edge.start[0] = AXES[0].travel;
        edge.start[1] = -AXES[1].travel;
        edge.payload = PAYLOAD_MAX;
        assert!(validate_request(&edge).is_ok());
        type Mutation = fn(&mut ForecastRequest);
        let cases: [(Mutation, &str); 7] = [
            (|r| r.schema = 1, "unsupported forecast schema"),
            (|r| r.horizon = 25, "horizon must be in 1..=24"),
            (|r| r.start[2] = f32::NAN, "forecast values must be finite"),
            (
                |r| r.start[1] = 0.36,
                "position is outside the gantry travel",
            ),
            (|r| r.start[3] = -1.6, "velocity exceeds simulator bounds"),
            (
                |r| r.command[0] = 1.01,
                "motor command exceeds action bounds",
            ),
            (|r| r.payload = -0.1, "payload must be in 0..=2 kg"),
        ];
        for (mutate, message) in cases {
            let mut invalid = request();
            mutate(&mut invalid);
            assert_eq!(validate_request(&invalid), Err(message));
        }
    }

    #[test]
    fn truth_rolls_each_axis_through_its_own_plant() {
        let actions = vec![[1.0, -1.0]; 30];
        let truth = simulate_truth([0.5, -0.3, 0.0, 0.0], 1.0, &actions);
        assert_eq!(truth[0], [0.5, -0.3, 0.0, 0.0]);
        assert_eq!(truth.len(), 31);
        let last = truth[30];
        assert_eq!(last, [AXES[0].travel, -AXES[1].travel, 0.0, 0.0]);
        let first = truth[1];
        let x = simulator::step(
            &AXES[0],
            1.0,
            AxisState {
                position: 0.5,
                velocity: 0.0,
            },
            1.0,
        );
        let y = simulator::step(
            &AXES[1],
            1.0,
            AxisState {
                position: -0.3,
                velocity: 0.0,
            },
            -1.0,
        );
        assert_eq!(first, [x.position, y.position, x.velocity, y.velocity]);
    }

    #[test]
    fn predicted_displacement_is_added_to_each_axis_start() {
        let x_rows = [[5.0, 0.7, 9.0, 9.0, 9.0], [10.0, 0.8, 9.0, 9.0, 9.0]];
        let y_rows = [[-2.0, -0.1, 9.0, 9.0, 9.0], [-4.0, -0.2, 9.0, 9.0, 9.0]];
        let observations: Vec<f32> = x_rows.iter().chain(&y_rows).flatten().copied().collect();
        let start = [0.1, -0.2, 0.3, 0.4];
        assert_eq!(
            predicted_states(start, &observations),
            vec![start, [0.6, -0.4, 0.7, -0.1], [1.1, -0.6, 0.8, -0.2]]
        );
    }

    #[test]
    fn forecast_replays_and_holds_each_branch_action() {
        let lab = Lab::try_new(57).expect("seeded dynamics model");
        let first = crate::block_on(lab.forecast(request())).expect("forecast");
        let replay = crate::block_on(lab.forecast(request())).expect("replay");
        assert_eq!(first, replay);
        let ids: Vec<_> = first.branches.iter().map(|branch| branch.id).collect();
        assert_eq!(ids, ["coast", "command", "brake"]);
        assert_eq!(first.branches[1].actions, vec![[0.8, -0.6]; 8]);
    }

    #[test]
    fn brake_servo_stops_each_moving_axis_and_holds_a_resting_one() {
        let lab = Lab::try_new(57).expect("seeded dynamics model");
        let mut moving = request();
        moving.start = [0.0, 0.0, 0.9, -1.2];
        moving.horizon = 24;
        let brake = &crate::block_on(lab.forecast(moving))
            .expect("forecast")
            .branches[2];
        assert_eq!(brake.actions[0], [-1.0, 1.0]);
        for (axis, start_velocity) in [(2, 0.9_f32), (3, -1.2)] {
            assert!(
                brake
                    .truth
                    .iter()
                    .all(|state| state[axis] * start_velocity >= 0.0),
                "brake reversed axis {axis}"
            );
            assert_eq!(brake.truth[24][axis], 0.0, "axis {axis} still moving");
        }
        assert!(
            brake
                .actions
                .iter()
                .flatten()
                .all(|command| command.abs() <= 1.0)
        );
        assert_eq!(brake.actions[23], [0.0, 0.0]);

        let mut resting = request();
        resting.start = [0.1, -0.2, 0.0, 0.0];
        let rest = resting.start;
        let brake = &crate::block_on(lab.forecast(resting))
            .expect("forecast")
            .branches[2];
        assert_eq!(brake.actions, vec![[0.0, 0.0]; 8]);
        assert!(brake.truth.iter().all(|state| *state == rest));
    }

    #[test]
    fn training_step_matches_seeded_fitter() {
        let seed = 57;
        let mut lab = Lab::try_new(seed).expect("seeded dynamics model");
        let mut reference = Lab::try_new(seed).expect("seeded reference dynamics model");

        for update in 1_u64..=2 {
            let report = lab.train_step_sync().expect("lab update");
            let batch =
                training_data::generate_batch(seed ^ update.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .expect("seeded batch");
            let outcome = reference
                .fitter
                .step_checked(
                    &batch,
                    Noise::Keyed {
                        key: NoiseKey::new(seed),
                        stream: StreamId::new(update),
                    },
                )
                .expect("fitter update");
            let loss = crate::block_on(outcome.loss_report()).expect("loss report");
            assert_eq!(report.updates, update);
            assert!(report.trained);
            assert_eq!(report.reconstruction_loss, loss.reconstruction);
            assert_eq!(report.kl_loss, loss.kl);
        }

        assert!(lab.describe_value().trained);
        assert_eq!(
            crate::block_on(lab.forecast(request())).expect("lab forecast"),
            crate::block_on(reference.forecast(request())).expect("fitter forecast")
        );
    }

    #[test]
    fn forecast_json_accepts_a_request_at_the_byte_limit_and_refuses_one_past_it() {
        let lab = Lab::try_new(57).expect("seeded dynamics model");
        let json = serde_json::to_string(&request()).expect("request JSON");
        let at_limit = format!("{json:<MAX_REQUEST_BYTES$}");
        assert_eq!(at_limit.len(), MAX_REQUEST_BYTES);
        let response = crate::block_on(lab.forecast_json(&at_limit)).expect("request at the limit");
        let expected = crate::block_on(lab.forecast(request())).expect("forecast");
        assert_eq!(
            response,
            serde_json::to_string(&expected).expect("response JSON")
        );
        let past_limit = format!("{at_limit} ");
        let error = crate::block_on(lab.forecast_json(&past_limit)).expect_err("over the limit");
        assert_eq!(error.to_string(), "forecast request exceeds byte limit");
    }
}

//! Reproducible, newly generated gantry trajectories for the starter and in-browser training.
//!
//! Each batch row is one axis of the XY gantry over one episode. Rows alternate between the x
//! and y axes; each draws a payload and a start state, then follows a pick-and-place servo
//! policy (proportional-derivative moves between random waypoints plus exploration) or, in
//! every sixth row, a jog that drives into an end-stop.

use burn::tensor::Device;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{ConfigInput, ResolvedConfig};

use crate::simulator;
use crate::simulator::{
    ACTION_LIMIT, AXES, Axis, AxisState, PAYLOAD_MAX, PAYLOAD_MIN, VELOCITY_LIMIT,
};

pub const EPISODES: usize = 24;
pub const TRANSITIONS: usize = 24;
/// Per-axis observation: displacement from the episode's measured start (dm), velocity (m/s),
/// inverse moving mass (1/kg), travel (m) and the start position as a fraction of travel. The
/// model predicts displacement, which is exactly zero at the first observation; the constant
/// start position tells it where the end-stops lie.
pub const OBS_DIM: usize = 5;
pub const ACTION_DIM: usize = 1;

const POSITION_GAIN: f32 = 5.0;
const VELOCITY_GAIN: f32 = 1.5;
const EXPLORATION: f32 = 0.3;

pub fn action_schema() -> ActionSchema {
    ActionSchema::Continuous {
        lower_bounds: vec![-ACTION_LIMIT],
        upper_bounds: vec![ACTION_LIMIT],
        units: vec!["normalized motor command".to_owned()],
        preprocessing: "identity".to_owned(),
    }
}

/// Displacement observation units per metre (decimetres). A 50 ms control step moves the tool
/// a few centimetres; in decimetres that motion sits well above the decoder's resolution.
pub const DISPLACEMENT_SCALE: f32 = 10.0;

pub fn training_config() -> Result<ResolvedConfig, Box<dyn std::error::Error>> {
    let mut layer = ConfigInput::new(OBS_DIM, ACTION_DIM);
    // One observation must carry displacement, velocity, mass, axis and start position
    // through the posterior, so the categorical latent is 8 groups of 16 classes (latent
    // width 128), wider than the library default of 8 x 8.
    layer.hidden = Field::Set(48);
    layer.groups = Field::Set(8);
    layer.classes = Field::Set(16);
    layer.feature = Field::Set(48);
    layer.action_schema = Field::Set(action_schema());
    Ok(ConfigInput::resolve_layers(&[layer])?)
}

/// The model's view of one axis: its state plus the constant plant conditioning features.
pub fn axis_observation(
    axis: &Axis,
    payload: f32,
    origin: f32,
    state: AxisState,
) -> [f32; OBS_DIM] {
    [
        (state.position - origin) * DISPLACEMENT_SCALE,
        state.velocity,
        1.0 / axis.moving_mass(payload),
        axis.travel,
        origin / axis.travel,
    ]
}

/// Servo command of the pick-and-place policy toward `target`, plus exploration.
fn servo_command(state: AxisState, target: f32, exploration: f32) -> f32 {
    (POSITION_GAIN * (target - state.position) - VELOCITY_GAIN * state.velocity + exploration)
        .clamp(-ACTION_LIMIT, ACTION_LIMIT)
}

pub fn generate_batch(seed: u64) -> Result<ValidatedTransitionBatch, Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let steps = TRANSITIONS + 1;
    let rows = EPISODES * steps;
    let mut observations = Vec::with_capacity(rows * OBS_DIM);
    let mut actions = Vec::with_capacity(rows * ACTION_DIM);

    for episode in 0..EPISODES {
        let axis = AXES[episode % AXES.len()];
        let payload = rng.random_range(PAYLOAD_MIN..=PAYLOAD_MAX);
        let mut state = AxisState {
            position: rng.random_range(-0.9 * axis.travel..=0.9 * axis.travel),
            velocity: rng.random_range(-0.5_f32..=0.5_f32),
        };
        let jog = (episode % 6 == 5).then(|| {
            let direction = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            direction * rng.random_range(0.6_f32..=ACTION_LIMIT)
        });
        let origin = state.position;
        let mut target = origin;
        for time in 0..steps {
            observations.extend(axis_observation(&axis, payload, origin, state));
            if time == TRANSITIONS {
                // dynamics model v1 reconstructs the current observation while successor
                // observations feed recurrent/KL terms. This is not a direct next-state target for
                // the action. The final action slot is padding required by the dense API.
                actions.push(0.0);
                continue;
            }
            if time % 8 == 0 {
                target = rng.random_range(-1.05 * axis.travel..=1.05 * axis.travel);
            }
            let exploration = rng.random_range(-EXPLORATION..=EXPLORATION);
            let action = jog.unwrap_or_else(|| servo_command(state, target, exploration));
            actions.push(action);
            state = simulator::step(&axis, payload, state, action);
            if state.velocity.abs() > VELOCITY_LIMIT {
                return Err(format!(
                    "gantry generator exceeded the velocity bound at episode {episode}, step {time}"
                )
                .into());
            }
        }
    }

    let input = TransitionDataInput::new(
        BatchShape::new(EPISODES, steps, OBS_DIM, ACTION_DIM),
        observations,
        actions,
        vec![true; rows],
        Some(action_schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    Ok(ValidatedTransitionBatch::try_from(input)?)
}

pub fn autodiff_device() -> Device {
    Device::flex().autodiff()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulator::{AXES, X_AXIS, Y_AXIS};

    #[test]
    fn axis_observation_measures_displacement_from_the_measured_start() {
        let state = AxisState {
            position: -0.21,
            velocity: 0.4,
        };
        let observation = axis_observation(&Y_AXIS, 0.9, 0.14, state);
        assert_eq!(observation, [-3.5, 0.4, 0.5, 0.35, 0.4]);
        let at_start = axis_observation(
            &X_AXIS,
            0.0,
            0.3,
            AxisState {
                position: 0.3,
                velocity: 0.0,
            },
        );
        assert_eq!(at_start, [0.0, 0.0, 1.0 / 3.2, 0.6, 0.5]);
    }

    #[test]
    fn gantry_batch_is_reproducible_physical_and_transition_aligned() {
        let first = generate_batch(91).expect("seeded gantry batch");
        let replay = generate_batch(91).expect("same gantry seed");
        assert_eq!(first.observations(), replay.observations());
        assert_eq!(first.actions(), replay.actions());
        assert_eq!(first.valid_rows(), EPISODES * (TRANSITIONS + 1));
        let steps = TRANSITIONS + 1;
        let mut axes_seen = [0_usize; 2];
        let mut stop_contacts = 0_usize;
        for episode in 0..EPISODES {
            let row = |time: usize| {
                let offset = (episode * steps + time) * OBS_DIM;
                &first.observations()[offset..offset + OBS_DIM]
            };
            let [displacement, _, inverse_mass, travel, _] =
                row(0).try_into().expect("five features");
            assert_eq!(displacement, 0.0);
            let axis_index = AXES
                .iter()
                .position(|axis| axis.travel == travel)
                .expect("row belongs to a declared axis");
            axes_seen[axis_index] += 1;
            let axis = AXES[axis_index];
            let payload = 1.0 / inverse_mass - axis.mass;
            assert!((-1e-4..=PAYLOAD_MAX + 1e-4).contains(&payload), "{payload}");
            for time in 0..TRANSITIONS {
                let current = row(time);
                let next = row(time + 1);
                let action = first.actions()[episode * steps + time];
                assert!(action.abs() <= ACTION_LIMIT);
                let position = |row: &[f32]| row[0] / DISPLACEMENT_SCALE + row[4] * axis.travel;
                assert!(position(current).abs() <= axis.travel + 1e-6);
                assert!(current[1].abs() <= VELOCITY_LIMIT);
                let expected = simulator::step(
                    &axis,
                    payload,
                    AxisState {
                        position: position(current),
                        velocity: current[1],
                    },
                    action,
                );
                assert!(
                    (position(next) - expected.position).abs() < 1e-4,
                    "{episode} {time}"
                );
                assert!(
                    (next[1] - expected.velocity).abs() < 1e-4,
                    "{episode} {time}"
                );
                assert_eq!(&next[2..], &current[2..]);
                if (position(next).abs() - axis.travel).abs() < 1e-6 {
                    stop_contacts += 1;
                }
            }
            assert_eq!(first.actions()[episode * steps + TRANSITIONS], 0.0);
        }
        assert_eq!(axes_seen, [EPISODES / 2, EPISODES / 2]);
        assert!(stop_contacts > 0, "training data never touches an end-stop");
    }
}

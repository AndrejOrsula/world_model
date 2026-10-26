//! Reproducible, newly generated trajectories for synthetic glider training.

use burn::tensor::Device;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{ConfigInput, ResolvedConfig};

use crate::simulator::{GliderState, step};

pub const EPISODES: usize = 24;
pub const TRANSITIONS: usize = 24;
pub const OBS_DIM: usize = 3;
pub const ACTION_DIM: usize = 1;

pub fn action_schema() -> ActionSchema {
    ActionSchema::Continuous {
        lower_bounds: vec![-1.0],
        upper_bounds: vec![1.0],
        units: vec!["normalized force".to_owned()],
        preprocessing: "identity".to_owned(),
    }
}

pub fn training_config() -> Result<ResolvedConfig, Box<dyn std::error::Error>> {
    let mut layer = ConfigInput::new(OBS_DIM, ACTION_DIM);
    layer.hidden = Field::Set(32);
    layer.groups = Field::Set(4);
    layer.classes = Field::Set(4);
    layer.feature = Field::Set(32);
    layer.action_schema = Field::Set(action_schema());
    Ok(ConfigInput::resolve_layers(&[layer])?)
}

pub fn generate_batch(seed: u64) -> Result<ValidatedTransitionBatch, Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let steps = TRANSITIONS + 1;
    let rows = EPISODES * steps;
    let mut observations = Vec::with_capacity(rows * OBS_DIM);
    let mut actions = Vec::with_capacity(rows * ACTION_DIM);

    for episode in 0..EPISODES {
        let drag = rng.random_range(0.75_f32..=0.98_f32);
        let mut state = GliderState {
            position: rng.random_range(-0.75_f32..=0.75_f32),
            velocity: rng.random_range(-0.45_f32..=0.45_f32),
        };
        let origin = state.position;
        for time in 0..steps {
            observations.extend([state.position - origin, state.velocity, drag]);
            if time < TRANSITIONS {
                let exploratory_force = rng.random_range(-0.55_f32..=0.55_f32);
                let action = (exploratory_force - 0.7 * state.position - 0.4 * state.velocity)
                    .clamp(-1.0, 1.0);
                let next = step(state, action, drag);
                if next.position.abs() > 1.75 || next.velocity.abs() > 1.4 {
                    return Err(format!(
                        "synthetic generator exceeded training bounds at episode {episode}, step {time}"
                    )
                    .into());
                }
                actions.push(action);
                state = next;
            } else {
                // dynamics model v1 reconstructs the current observation while successor
                // observations feed recurrent/KL terms. This is not a direct next-state target for
                // the action. The final action slot is padding required by the dense API.
                actions.push(0.0);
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

    #[test]
    fn synthetic_batch_is_reproducible_bounded_and_transition_aligned() {
        let first = generate_batch(91).expect("seeded synthetic batch");
        let replay = generate_batch(91).expect("same synthetic seed");
        assert_eq!(first.observations(), replay.observations());
        assert_eq!(first.actions(), replay.actions());
        assert_eq!(first.valid_rows(), EPISODES * (TRANSITIONS + 1));
        let steps = TRANSITIONS + 1;
        for episode in 0..EPISODES {
            for time in 0..TRANSITIONS {
                let row = episode * steps + time;
                let offset = row * OBS_DIM;
                let current_position = first.observations()[offset];
                let current_velocity = first.observations()[offset + 1];
                let drag = first.observations()[offset + 2];
                let action = first.actions()[row];
                let expected_velocity = drag * current_velocity + 0.1 * action;
                let expected_position = current_position + 0.2 * expected_velocity;
                let next_offset = (row + 1) * OBS_DIM;
                assert!(current_position.abs() <= 1.75);
                assert!(current_velocity.abs() <= 1.4);
                assert!(action.abs() <= 1.0);
                assert!((first.observations()[next_offset] - expected_position).abs() < 1e-6);
                assert!((first.observations()[next_offset + 1] - expected_velocity).abs() < 1e-6);
                assert_eq!(first.observations()[next_offset + 2], drag);
            }
            assert_eq!(first.observations()[episode * steps * OBS_DIM], 0.0);
            assert_eq!(first.actions()[episode * steps + TRANSITIONS], 0.0);
        }
    }
}

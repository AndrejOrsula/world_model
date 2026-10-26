//! Deterministic one-axis inertial glider simulator.

use serde::{Deserialize, Serialize};

pub const POSITION_LIMIT: f32 = 2.0;
pub const VELOCITY_LIMIT: f32 = 1.5;
pub const ACTION_LIMIT: f32 = 1.0;
pub const POSITION_STEP: f32 = 0.2;
pub const FORCE_SCALE: f32 = 0.1;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct GliderState {
    pub position: f32,
    pub velocity: f32,
}

pub fn step(state: GliderState, action: f32, drag: f32) -> GliderState {
    let velocity = drag * state.velocity + FORCE_SCALE * action;
    GliderState {
        position: state.position + POSITION_STEP * velocity,
        velocity,
    }
}

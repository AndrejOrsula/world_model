//! Rust/WASM model boundary and reproducible synthetic gantry-robot engine.

#[cfg(not(target_arch = "wasm32"))]
mod block_on;
pub mod engine;
mod simulator;
pub mod training_data;

/// Version of the JSON protocol shared by the browser worker and model.
pub const PROTOCOL_SCHEMA: u32 = 2;

#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use block_on::block_on;
pub use engine::{ForecastRequest, ForecastResponse, Lab, LabDescription};
pub use simulator::{AXES, Axis, AxisState, step as simulator_step};
pub use training_data::{generate_batch, training_config};

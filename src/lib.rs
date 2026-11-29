//! [Burn](https://burn.dev) world models for action-conditioned forecasts. [`dynamics`] predicts
//! observations and supports sequence losses and fitting.
//!
//! [Checked inputs](data) · [Layered configuration](config) · [Metrics](metrics) ·
//! [Checkpoint formats](snapshot)
//!
//! # Example
//!
//! An untrained dynamics model takes one four-value observation and forecasts three steps for three
//! two-value actions.
//!
//! ```
//! # #![allow(unused_imports)]
//! use std::num::NonZeroUsize;
//!
//! use burn::tensor::{Device, Tensor};
//! use world_model::dynamics::ConfigInput;
//!
//! # #[cfg(feature = "flex")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let device = Device::flex();
//! let model = ConfigInput::resolve_layers(&[])?.build_model(&device)?;
//! let carry = model.initial_carry(NonZeroUsize::new(1).expect("one sample"))?;
//!
//! let observation = Tensor::from_data([[0.1_f32, -0.2, 0.3, 0.4]], &device);
//! let posterior = model.observe_mean_field(&carry, observation)?;
//! let actions = Tensor::from_data([[[1.0_f32, 0.0], [0.0, 1.0], [1.0, 0.0]]], &device);
//! let forecast = model.forecast_mean_field(&posterior, actions)?;
//! assert_eq!(forecast.future_observations.dims(), [1, 3, 4]);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "flex"))]
//! # fn main() {}
//! ```
//!
//! # Features
//!
//! The default backend is single-threaded Flex. `simd` vectorizes kernels, `rayon` adds
//! parallelism, and `wgpu` enables device selection.
//!
//! `training` enables dynamics model fitting. `checkpoint` adds inference snapshots and includes
//! `serde`. Enable both to resume fitting.
//!
//! On aarch64 Linux, debug builds can fail with `instruction requires: fullfp16`. Set
//! `opt-level = 3` for `gemm-f16` under `[profile.dev.package]` in the workspace root manifest.

pub mod config;
pub mod data;
mod distributions;
pub mod dynamics;
pub mod error;
mod internal;
pub mod metrics;
pub mod snapshot;

/// Experimental shared layers, encoders, samplers, losses, two-hot transforms and dynamics model
/// objectives.
///
/// Compatibility constructors check dimensions and F32 parameter sizes. Callers set resource
/// budgets. Tensor shapes and devices must match. [`run_sequence`](crate::unstable::run_sequence),
/// [`run_sequence_async`](crate::unstable::run_sequence_async), and
/// [`model_horizon_error`](crate::unstable::model_horizon_error) check shapes from metadata and
/// document their value readbacks.
pub mod unstable {
    pub use crate::distributions::{
        continue_bce, soft_latent_unimix, straight_through_unimix, straight_through_unimix_async,
    };
    pub use crate::dynamics::core::{Dynamics, DynamicsConfig};
    pub use crate::dynamics::sequence_objective::{
        SeqLosses, SequenceInputs, model_horizon_error, run_sequence, run_sequence_async,
    };
    pub use crate::internal::nn::{
        ConvEncoder, GruCell, LatentEncoder, MixedComponentDescriptor, MixedEncoder, MixedPart,
        MixedPixelsPart, MixedStatePart, Mlp,
    };
    pub use crate::twohot::{Twohot, TwohotError, symexp, symlog};
}

mod twohot;

#[cfg(doctest)]
mod doctests;

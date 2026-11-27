//! Experimental [Burn](https://burn.dev) models for action-conditioned forecasts. [`dynamics`]
//! predicts observations and supports sequence losses and fitting.
//!
//! [Checked inputs](data) · [Layered configuration](config) · [Metrics](metrics) ·
//! [Checkpoint formats](snapshot)
//!
//! # Features
//!
//! The default backend is single-threaded Flex. `simd` vectorizes kernels, `rayon` adds
//! parallelism, and `wgpu` enables device selection.
//!
//! `training` enables dynamics model fitting. `checkpoint` adds inference snapshots and includes `serde`.
//! Enable both to resume fitting. [Feature reference](https://docs.rs/crate/world_model/0.1.0#features)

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

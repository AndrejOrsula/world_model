//! Experimental [Burn](https://burn.dev) models that predict the effects of actions. The latent
//! dynamics model ([`dynamics`]) forecasts observations and supports sequence losses and fitting.
//!
//! [Checked inputs](data) · [Layered configuration](config) · [Metrics](metrics) ·
//! [Checkpoint formats](snapshot)
//!
//! # Features
//!
//! | Feature | Meaning |
//! | --- | --- |
//! | `flex` | Default single-threaded CPU backend. |
//! | `training` | Burn autodiff, optimizers and standalone dynamics model fitting. |
//! | `serde` | Configuration and action-schema serialization. |
//! | `checkpoint` | Versioned inference snapshots. With `training`, also resumable trainer checkpoints. Implies `serde`. |
//! | `simd`, `rayon` | SIMD and parallel Flex kernels. Numerical comparisons use declared tolerances. |
//! | `wgpu` | WGPU backend. Callers select the runtime device. |

pub mod config;
pub mod data;
mod distributions;
pub mod dynamics;
pub mod error;
mod internal;
pub mod metrics;
pub mod snapshot;

/// Shared layers, encoders, samplers, losses, two-hot transforms and dynamics model sequence
/// objectives. This experimental API may change in any release.
///
/// The `try_new_compat` constructors check dimensions and F32 allocation sizes. You set the
/// resource budget.
///
/// Supply tensors with expected shapes on matching devices.
/// [`run_sequence`](crate::unstable::run_sequence),
/// [`run_sequence_async`](crate::unstable::run_sequence_async), and
/// [`model_horizon_error`](crate::unstable::model_horizon_error) validate shapes from metadata.
/// Their docs describe value readbacks.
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

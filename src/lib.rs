//! Experimental models on [Burn](https://burn.dev). [`dynamics`] forecasts observations from
//! actions. The dynamics model also provides sequence losses and optional fitting.
//!
//! See [`data`] for checked inputs, [`config`] for layered configuration, [`metrics`] for
//! forecast scores, and [`snapshot`] for checkpoint formats.
//!
//! # Features
//!
//! | Feature | Meaning |
//! | --- | --- |
//! | `flex` | Default single-threaded CPU backend. |
//! | `training` | Burn autodiff, optimizers and standalone dynamics model fitting. |
//! | `serde` | Configuration and action-schema serialization. |
//! | `checkpoint` | Versioned inference snapshots. With `training`, also resumable trainer checkpoints. Implies `serde`. |
//! | `simd` | SIMD Flex kernels. Numerical comparisons use declared tolerances. |
//! | `rayon` | Parallel Flex kernels. Numerical comparisons use declared tolerances. |
//! | `wgpu` | WGPU backend. Callers select the runtime device. |

pub mod config;
pub mod data;
mod distributions;
pub mod dynamics;
pub mod error;
mod internal;
pub mod metrics;
pub mod snapshot;

/// Building blocks for downstream model adapters.
///
/// Includes network layers, mixed encoders, latent samplers, losses, two-hot transforms, and
/// dynamics model sequence objectives. That method and these exports may change in any release. The
/// `try_new_compat` constructors check positive dimensions, derived widths and representable F32
/// parameter sizes before allocation. Callers set their own resource budgets.
///
/// Supply tensors with the expected shapes on matching devices.
/// [`run_sequence`](crate::unstable::run_sequence),
/// [`run_sequence_async`](crate::unstable::run_sequence_async) and
/// [`model_horizon_error`](crate::unstable::model_horizon_error) check shapes from metadata.
/// Their API docs describe the value readbacks during evaluation.
///
/// The repository tests each export in `tests/unstable_api.rs`, outside the published crate.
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

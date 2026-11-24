//! Experimental action-conditioned models on [Burn](https://burn.dev). Forecast observations
//! with the latent dynamics model ([`dynamics`]), which also provides sequence losses and an
//! optional fitter.
//!
//! Use [`data`] to check batches, [`config`] to inspect configuration resolution, [`metrics`] to
//! score forecasts, and [`snapshot`] for format versions, size limits and producer information.
//!
//! # Features
#![doc = document_features::document_features!()]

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
/// This module also provides latent samplers, continuation loss, two-hot targets and transforms,
/// and the legacy dynamics model sequence objective and horizon diagnostic. These exports and
/// `from_parts` may change in any release.
///
/// The `try_new_compat` constructors check positive dimensions, derived widths and representable
/// F32 parameter sizes before allocation. Callers set their own resource budgets.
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

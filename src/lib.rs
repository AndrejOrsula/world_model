//! Experimental action-conditioned predictive models on [Burn](https://burn.dev): a latent
//! dynamics model ([`dynamics`]) with forecasts, sequence losses and an optional standalone
//! fitter.
//!
//! [`data`] holds the checked ingress types, [`config`] the layered configuration report,
//! [`snapshot`] the versioned snapshot limits and provenance, and [`metrics`] a streaming error
//! metric.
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

/// Concrete composition primitives needed by downstream model adapters.
///
/// These exports are unstable composition API and may change in any release. They are the pieces a
/// reinforcement-learning consumer needs to assemble its own agent around the models: the network
/// modules and the mixed encoder's descriptor and parts, the latent samplers and continuation BCE,
/// the two-hot codec with its transforms, and the legacy dynamics model sequence objective with its
/// horizon diagnostic. The repository tests each export directly (`tests/unstable_api.rs`, not part
/// of the package). The `try_new_compat` constructors validate positive dimensions, derived widths,
/// and representable F32 parameter bytes before allocation; they do not impose a resource-admission
/// budget. Callers remain responsible for tensor shapes and matching devices, except that
/// `run_sequence`, `run_sequence_async` and `model_horizon_error` check their tensors' shapes from
/// metadata. Synchronous helpers do not read tensor values back to validate them.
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

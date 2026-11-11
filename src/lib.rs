#![doc = document_features::document_features!()]

//! Reusable predictive models and shared numerical primitives.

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
/// These exports are unstable composition API, enumerated from what Oniro's cutover onto this crate
/// consumes: the network modules and the mixed encoder's descriptor and parts, the latent samplers
/// and continuation BCE, the two-hot codec with its transforms, and the legacy dynamics model
/// sequence objective with its horizon diagnostic. Each export has a direct test in
/// `tests/unstable_api.rs`. The `try_new_compat` constructors validate positive dimensions, derived
/// widths, and representable F32 parameter bytes before allocation; they do not impose a
/// resource-admission budget. Callers remain responsible for tensor shapes and matching devices,
/// except that `run_sequence`, `run_sequence_async` and `model_horizon_error` check their tensors'
/// shapes from metadata. Synchronous helpers do not read tensor values back to validate them.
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

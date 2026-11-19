//! Latent dynamics model: configuration, inference carries, forecasts, losses and
//! training.

pub mod carry;
pub mod config;
pub(crate) mod core;
pub mod forecast;
mod identity;
pub mod losses;
pub mod model;
pub mod noise;
pub(crate) mod sequence_objective;
#[cfg(feature = "training")]
pub mod training;

pub use carry::{Carry, Posterior, WeightRevision};
pub use config::{ConfigInput, DYNAMICS_DEFAULTS_VERSION, ResolvedConfig};
pub use forecast::{Forecast, ForecastLimits, SampledForecast};
pub use losses::{DynamicsLosses, Objective, SequenceObjectiveLosses};
pub use model::{Init, Model, PreparedTransitions, TransitionOutputs};
pub use noise::{Noise, NoiseKey, StreamId};
#[cfg(feature = "training")]
pub use training::{FitLossReport, FitOutcome, FitState, Fitter, Recipe};

pub use crate::config::{ConfigOrigin, FieldOperation, ResolutionEntry, ResolutionReport};

#[cfg(feature = "checkpoint")]
pub(crate) mod snapshot;

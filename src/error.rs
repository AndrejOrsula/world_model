//! Errors returned by configuration, data, model, objective, recipe, snapshot and fit APIs.

#[cfg(feature = "training")]
use burn::backend::ExecutionError;
#[cfg(feature = "checkpoint")]
use burn::store::{RecordError, SafetensorsStoreError};
#[cfg(feature = "checkpoint")]
use safetensors::SafeTensorError;
use thiserror::Error;

#[cfg(all(feature = "checkpoint", feature = "training"))]
use crate::snapshot::TrainerStream;

/// Model configuration validation or resolution errors.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    #[error("configuration field {field} has invalid value: {reason}")]
    Invalid {
        field: &'static str,
        reason: &'static str,
    },
    #[error("dimension overflow while resolving {field}")]
    DimensionOverflow { field: &'static str },
    #[error("configuration field {field} is required and cannot be cleared")]
    ClearRequired { field: &'static str },
}

/// Objective configuration or term-computation errors.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ObjectiveError {
    #[error("objective field {field} has invalid value: {reason}")]
    Invalid {
        field: &'static str,
        reason: &'static str,
    },
}

#[cfg(feature = "training")]
/// Training recipe validation errors.
#[derive(Debug, Error, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RecipeError {
    #[error("recipe field {field} must be finite and nonnegative")]
    InvalidWeight { field: &'static str },
    #[error("recipe learning_rate must be finite and positive")]
    InvalidLearningRate,
}

/// Input data validation and tensor readback errors.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DataError {
    #[error("{field} has shape {actual:?}, expected {expected:?}")]
    Shape {
        field: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("{field} contains a non-finite value at index {index}")]
    NonFinite { field: &'static str, index: usize },
    #[error("{field} has invalid value at index {index}")]
    InvalidValue { field: &'static str, index: usize },
    #[error("dimension product overflow while validating {field}")]
    DimensionOverflow { field: &'static str },
    #[error("data exceeds the {what} limit")]
    Limit { what: &'static str },
    #[error("tensor readback failed for {field}")]
    TensorReadback { field: &'static str },
}

/// Model operation errors, including incompatible inputs and recurrent state.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelError {
    /// Carry or posterior predates a weight change.
    #[error("carry belongs to a different model weight revision")]
    StaleCarry,
    /// Carry or posterior configuration digest differs from the model.
    #[error(
        "state configuration digest {actual:#034x} does not match model configuration {expected:#034x}"
    )]
    ConfigMismatch { expected: u128, actual: u128 },
    /// Carry or posterior semantic identity differs from the model.
    #[error("state configuration identity does not match the model configuration")]
    SemanticIdentityMismatch,
    /// Input tensor or recurrent state uses a different device or autodiff mode.
    #[error("tensor or state belongs to a different device or autodiff mode")]
    DeviceMismatch,
    #[error("invalid model input: {0}")]
    InvalidInput(&'static str),
    #[error("model operation exceeds the {what} limit")]
    Limit { what: &'static str },
    #[error("{field} has shape {actual:?}, expected {expected:?}")]
    Shape {
        field: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("tensor readback failed for {0}")]
    TensorReadback(&'static str),
}

#[cfg(feature = "checkpoint")]
/// Model or trainer checkpoint read, validation or write errors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SnapshotError {
    #[error("invalid checkpoint manifest: {reason}")]
    Manifest { reason: String },
    #[error("invalid checkpoint JSON")]
    Json(#[from] serde_json::Error),
    #[error("invalid checkpoint JSON at {path}")]
    JsonPath {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported checkpoint format version {0}")]
    Version(u32),
    #[error("checkpoint weight digest does not match manifest")]
    Digest,
    #[error("invalid checkpoint weights: {reason}")]
    Weights { reason: &'static str },
    #[error("invalid SafeTensors data")]
    SafeTensors(#[source] SafeTensorError),
    #[error("checkpoint exceeds {what} limit")]
    Limit { what: &'static str },
    #[error("checkpoint does not match requested model configuration")]
    ConfigMismatch,
    #[error("trainer recipe does not match checkpoint recipe")]
    RecipeMismatch,
    #[error("invalid trainer optimizer record: {reason}")]
    Optimizer { reason: String },
    #[error("trainer checkpoint is missing optimizer state for parameter {path:?}")]
    MissingOptimizerState { path: String },
    /// Optimizer record presence disagrees with completed fit steps.
    #[error("optimizer state has {state_tensors} tensors at fit step {fit_steps}")]
    OptimizerProgressMismatch {
        fit_steps: u64,
        state_tensors: usize,
    },
    #[error("duplicate trainer RNG stream {stream:?}")]
    #[cfg(feature = "training")]
    /// RNG snapshot has multiple cursors for one trainer stream.
    DuplicateRngStream { stream: TrainerStream },
    #[error("optimizer record codec failed")]
    BurnPack(#[source] burn::store::burn_pack::Error),
    #[error("Burn optimizer record failed")]
    BurnRecord(#[source] RecordError),
    #[error("checkpoint store operation failed")]
    Store(#[source] SafetensorsStoreError),
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error("backend device query failed: {reason}")]
    Backend { reason: String },
}

#[cfg(feature = "training")]
/// Training step validation or application errors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FitError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Data(#[from] DataError),
    #[error(transparent)]
    Objective(#[from] ObjectiveError),
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    #[error("training loss readback failed")]
    Readback(#[source] ExecutionError),
    #[error("recipe-weighted total is non-finite")]
    NonFiniteTotal,
    #[error("fitter step counter exhausted")]
    StepCounterOverflow,
}

//! Error types returned by configuration, data, model, objective, recipe, snapshot and fit
//! operations.

#[cfg(feature = "training")]
use burn::backend::ExecutionError;
#[cfg(feature = "checkpoint")]
use burn::store::RecordError;
#[cfg(feature = "checkpoint")]
use burn_store::SafetensorsStoreError;
#[cfg(feature = "checkpoint")]
use safetensors::SafeTensorError;
use thiserror::Error;

#[cfg(all(feature = "checkpoint", feature = "training"))]
use crate::snapshot::TrainerStream;

/// Errors raised while validating or resolving model configuration.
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

/// Errors raised while validating objective configuration or computing its terms.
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
/// Errors raised while validating a training recipe.
#[derive(Debug, Error, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RecipeError {
    #[error("recipe field {field} must be finite and nonnegative")]
    InvalidWeight { field: &'static str },
    #[error("recipe learning_rate must be finite and positive")]
    InvalidLearningRate,
}

/// Errors raised while validating input data and tensor readbacks.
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

/// Errors raised by model operations, including incompatible inputs and recurrent state.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelError {
    /// A carry or posterior was created before the model's weights changed.
    #[error("carry belongs to a different model weight revision")]
    StaleCarry,
    /// A carry or posterior's configuration digest differs from the current model's digest.
    #[error(
        "state configuration digest {actual:#034x} does not match model configuration {expected:#034x}"
    )]
    ConfigMismatch { expected: u128, actual: u128 },
    /// A carry or posterior's semantic configuration identity differs from the model's.
    #[error("state configuration identity does not match the model configuration")]
    SemanticIdentityMismatch,
    /// An input tensor or recurrent state is on a different device or autodiff mode.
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
/// Errors raised while reading, validating, or writing model and trainer checkpoints.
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
    /// The optimizer record's presence disagrees with whether any fit steps were completed.
    #[error("optimizer state has {state_tensors} tensors at fit step {fit_steps}")]
    OptimizerProgressMismatch {
        fit_steps: u64,
        state_tensors: usize,
    },
    #[error("duplicate trainer RNG stream {stream:?}")]
    #[cfg(feature = "training")]
    /// An RNG snapshot contains more than one cursor for the same trainer stream.
    DuplicateRngStream { stream: TrainerStream },
    #[error("optimizer record codec failed")]
    BurnPack(#[source] burn_pack::Error),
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
/// Errors raised while validating or applying a training step.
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

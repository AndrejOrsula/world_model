//! Host-side metrics for finite prediction/target pairs. Callers handle dataset splitting,
//! normalization, horizon aggregation, and acceptance policy.

use std::error::Error;
use std::fmt;
use std::fmt::{Display, Formatter};

/// Error accumulating or reporting paired squared errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SquaredErrorError {
    /// A prediction or target was not finite.
    NonFiniteInput,
    /// The count or squared-error sum would overflow.
    Overflow,
    /// A mean was requested before any pairs were added.
    Empty,
    /// Prediction and target slices had different lengths.
    LengthMismatch { predicted: usize, target: usize },
}

impl Display for SquaredErrorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput => f.write_str("prediction and target must be finite"),
            Self::Overflow => f.write_str("squared-error accumulation overflowed"),
            Self::Empty => f.write_str("cannot compute a mean from zero pairs"),
            Self::LengthMismatch { predicted, target } => write!(
                f,
                "prediction length {predicted} differs from target length {target}"
            ),
        }
    }
}

impl Error for SquaredErrorError {}

/// Streaming squared-error sum. [`update`](Self::update) and [`merge`](Self::merge) preserve the
/// previous sum and count on error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SquaredError {
    count: u64,
    sum: f64,
}

impl SquaredError {
    /// Create an empty accumulator.
    pub const fn new() -> Self {
        Self { count: 0, sum: 0.0 }
    }

    /// Number of accumulated pairs.
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Add one finite pair. Returns [`SquaredErrorError::NonFiniteInput`] or
    /// [`SquaredErrorError::Overflow`] without changing the accumulator on error.
    pub fn update(&mut self, predicted: f64, target: f64) -> Result<(), SquaredErrorError> {
        if !predicted.is_finite() || !target.is_finite() {
            return Err(SquaredErrorError::NonFiniteInput);
        }
        let error = predicted - target;
        let squared_error = error * error;
        self.merge(Self {
            count: 1,
            sum: squared_error,
        })
    }

    /// Add equally sized slices. Unequal lengths return [`SquaredErrorError::LengthMismatch`].
    /// Other errors come from [`Self::update`]. Earlier pairs remain added if a later update fails.
    pub fn update_slices(
        &mut self,
        predicted: &[f64],
        target: &[f64],
    ) -> Result<(), SquaredErrorError> {
        if predicted.len() != target.len() {
            return Err(SquaredErrorError::LengthMismatch {
                predicted: predicted.len(),
                target: target.len(),
            });
        }
        for (&predicted, &target) in predicted.iter().zip(target) {
            self.update(predicted, target)?;
        }
        Ok(())
    }

    /// Merge another accumulator. [`SquaredErrorError::Overflow`] leaves `self` unchanged.
    pub fn merge(&mut self, other: Self) -> Result<(), SquaredErrorError> {
        let count = self
            .count
            .checked_add(other.count)
            .ok_or(SquaredErrorError::Overflow)?;
        let sum = self.sum + other.sum;
        if !sum.is_finite() {
            return Err(SquaredErrorError::Overflow);
        }
        self.count = count;
        self.sum = sum;
        Ok(())
    }

    /// Return mean squared error, or [`SquaredErrorError::Empty`] if no pairs were added.
    pub fn mse(&self) -> Result<f64, SquaredErrorError> {
        if self.count == 0 {
            return Err(SquaredErrorError::Empty);
        }
        Ok(self.sum / self.count as f64)
    }

    /// Return root mean squared error, or [`SquaredErrorError::Empty`] if no pairs were added.
    pub fn rmse(&self) -> Result<f64, SquaredErrorError> {
        self.mse().map(f64::sqrt)
    }
}

/// Mean squared error for paired finite slices. Returns [`SquaredErrorError::LengthMismatch`],
/// [`SquaredErrorError::NonFiniteInput`] or [`SquaredErrorError::Overflow`] for invalid input
/// or arithmetic overflow. Two empty slices return [`SquaredErrorError::Empty`].
pub fn mean_squared_error(predicted: &[f64], target: &[f64]) -> Result<f64, SquaredErrorError> {
    squared_errors(predicted, target)?.mse()
}

/// Square root of [`mean_squared_error`], with the same input requirements and errors.
pub fn root_mean_squared_error(
    predicted: &[f64],
    target: &[f64],
) -> Result<f64, SquaredErrorError> {
    squared_errors(predicted, target)?.rmse()
}

fn squared_errors(predicted: &[f64], target: &[f64]) -> Result<SquaredError, SquaredErrorError> {
    let mut errors = SquaredError::new();
    errors.update_slices(predicted, target)?;
    Ok(errors)
}

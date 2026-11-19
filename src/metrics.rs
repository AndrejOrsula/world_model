//! Host-side metrics for paired forecast values.
//!
//! These primitives score finite prediction/target pairs. Dataset splitting,
//! normalization, horizon aggregation, and acceptance policy belong to callers.

use std::error::Error;
use std::fmt;
use std::fmt::{Display, Formatter};

/// Failure while accumulating or reporting paired squared errors.
///
/// Accumulation can fail for non-finite inputs or overflow. Reporting a mean
/// can fail for an empty accumulator, and slice-based metrics can also fail
/// when their inputs have different lengths.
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

/// Streaming sum of squared errors for finite paired values.
///
/// Updates reject non-finite inputs and arithmetic or count overflow. A failed
/// single-pair update leaves this accumulator unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SquaredError {
    count: u64,
    sum: f64,
}

impl SquaredError {
    /// Creates an empty accumulator.
    pub const fn new() -> Self {
        Self { count: 0, sum: 0.0 }
    }

    /// Number of successfully accumulated pairs.
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Adds one finite `(predicted, target)` pair.
    ///
    /// Returns [`SquaredErrorError::NonFiniteInput`] for non-finite values or
    /// [`SquaredErrorError::Overflow`] if subtraction, squaring, summation, or
    /// the pair count overflows. On error, the accumulator remains unchanged.
    pub fn update(&mut self, predicted: f64, target: f64) -> Result<(), SquaredErrorError> {
        if !predicted.is_finite() || !target.is_finite() {
            return Err(SquaredErrorError::NonFiniteInput);
        }
        let error = predicted - target;
        let squared_error = error * error;
        let sum = self.sum + squared_error;
        let count = self
            .count
            .checked_add(1)
            .ok_or(SquaredErrorError::Overflow)?;
        if !sum.is_finite() {
            return Err(SquaredErrorError::Overflow);
        }
        self.sum = sum;
        self.count = count;
        Ok(())
    }

    /// Adds every pair from equally sized slices.
    ///
    /// Returns [`SquaredErrorError::LengthMismatch`] if the slice lengths
    /// differ. Non-finite values or arithmetic overflow return the matching
    /// error from [`Self::update`]. If an error occurs after earlier pairs
    /// were added, those earlier updates remain applied.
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

    /// Merges another accumulator.
    ///
    /// Returns [`SquaredErrorError::Overflow`] if the combined count or sum
    /// overflows. On error, `self` remains unchanged.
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

    /// Returns the mean squared error, or [`SquaredErrorError::Empty`] when
    /// no pairs were added.
    pub fn mse(&self) -> Result<f64, SquaredErrorError> {
        if self.count == 0 {
            return Err(SquaredErrorError::Empty);
        }
        let mse = self.sum / self.count as f64;
        if mse.is_finite() {
            Ok(mse)
        } else {
            Err(SquaredErrorError::Overflow)
        }
    }

    /// Returns the root mean squared error, or [`SquaredErrorError::Empty`]
    /// when no pairs were added.
    pub fn rmse(&self) -> Result<f64, SquaredErrorError> {
        self.mse().map(f64::sqrt)
    }
}

/// Computes mean squared error for equally sized finite slices.
///
/// Returns [`SquaredErrorError::LengthMismatch`] for different slice lengths,
/// [`SquaredErrorError::NonFiniteInput`] for non-finite values,
/// [`SquaredErrorError::Overflow`] for arithmetic overflow, or
/// [`SquaredErrorError::Empty`] when both slices are empty.
pub fn mean_squared_error(predicted: &[f64], target: &[f64]) -> Result<f64, SquaredErrorError> {
    squared_errors(predicted, target)?.mse()
}

/// Computes root mean squared error for equally sized finite slices.
///
/// Returns [`SquaredErrorError::LengthMismatch`] for different slice lengths,
/// [`SquaredErrorError::NonFiniteInput`] for non-finite values,
/// [`SquaredErrorError::Overflow`] for arithmetic overflow, or
/// [`SquaredErrorError::Empty`] when both slices are empty.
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

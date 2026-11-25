//! Dynamics model objective coefficients and returned loss terms.

use burn::tensor::Tensor;

use crate::error::ObjectiveError;

/// KL shaping coefficients. Values must be finite and representable as `f32`. `free_bits` and
/// `kl_scale` are nonnegative. `kl_balance` is in `0..=1`. Defaults are `free_bits = 0.1`,
/// `kl_balance = 0.8`, and `kl_scale = 0.2`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Objective {
    free_bits: f64,
    kl_balance: f64,
    kl_scale: f64,
}

/// Whether conversion to `f32` remains finite and preserves nonzero values.
fn representable_as_f32(value: f64) -> bool {
    let narrowed = value as f32;
    value.is_finite() && narrowed.is_finite() && (value == 0.0 || narrowed != 0.0)
}

impl Objective {
    /// Create an objective from KL shaping coefficients.
    ///
    /// Values must be finite and representable as `f32`. `free_bits` and `kl_scale` must be
    /// nonnegative. `kl_balance` must be in `0..=1`.
    pub fn new(free_bits: f64, kl_balance: f64, kl_scale: f64) -> Result<Self, ObjectiveError> {
        if !representable_as_f32(free_bits) || free_bits < 0.0 {
            return Err(ObjectiveError::Invalid {
                field: "free_bits",
                reason: "must be finite and nonnegative",
            });
        }
        if !representable_as_f32(kl_balance) || !(0.0..=1.0).contains(&kl_balance) {
            return Err(ObjectiveError::Invalid {
                field: "kl_balance",
                reason: "must be finite and in [0, 1]",
            });
        }
        if !representable_as_f32(kl_scale) || kl_scale < 0.0 {
            return Err(ObjectiveError::Invalid {
                field: "kl_scale",
                reason: "must be finite and nonnegative",
            });
        }
        Ok(Self {
            free_bits,
            kl_balance,
            kl_scale,
        })
    }
    /// Return the free-bits floor.
    pub fn free_bits(self) -> f64 {
        self.free_bits
    }
    /// Return the KL balance coefficient.
    pub fn kl_balance(self) -> f64 {
        self.kl_balance
    }
    /// Return the KL scale.
    pub fn kl_scale(self) -> f64 {
        self.kl_scale
    }
}

impl Default for Objective {
    fn default() -> Self {
        Self {
            free_bits: 0.1,
            kl_balance: 0.8,
            kl_scale: 0.2,
        }
    }
}

#[must_use]
#[non_exhaustive]
#[derive(Debug)]
/// Aggregate reconstruction and shaped KL terms, each a rank-1 tensor.
pub struct DynamicsLosses {
    /// Aggregate reconstruction loss.
    pub reconstruction: Tensor<1>,
    /// Aggregate KL loss after the objective's KL shaping.
    pub kl: Tensor<1>,
}

/// Normalized terms from the full sequence objective. Each is a one-element tensor on the model's
/// graph. Reconstruction, reward, KL, and continuation divide by `max(mask_sum, 1)`. Open-loop
/// reconstruction divides by `max(predicted_mask_sum, 1)`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct SequenceObjectiveLosses {
    /// Feature-mean squared reconstruction error, normalized by `max(mask_sum, 1)`.
    pub reconstruction: Tensor<1>,
    /// Reward loss over `[h_t, z_t, a_t]`. It uses scalar-head squared error or categorical-head
    /// symlog two-hot cross-entropy and is normalized like `reconstruction`.
    pub reward: Tensor<1>,
    /// Balanced posterior-prior KL with summed free-bits floor. Normalized like `reconstruction`.
    pub kl: Tensor<1>,
    /// Reconstruction after posterior warmup and prior rollout. Normalized by predicted valid rows.
    pub open_loop: Tensor<1>,
    /// Continuation binary cross-entropy, normalized like `reconstruction`.
    pub continuation: Tensor<1>,
}

impl DynamicsLosses {
    /// Combine reconstruction and KL terms as `reconstruction + kl * kl_scale`.
    ///
    /// Consume the terms and return their weighted total as a rank-1 tensor.
    pub fn weighted_total(self, kl_scale: f32) -> Tensor<1> {
        self.reconstruction + self.kl.mul_scalar(kl_scale)
    }
}

#[cfg(test)]
mod objective_tests {
    use super::*;

    #[test]
    fn objective_defaults_match_compatibility_coefficients_and_validate() {
        assert_eq!(Objective::default().free_bits(), 0.1);
        assert_eq!(Objective::default().kl_balance(), 0.8);
        assert_eq!(Objective::default().kl_scale(), 0.2);
        assert!(matches!(
            Objective::new(f64::NAN, 0.8, 0.2),
            Err(ObjectiveError::Invalid {
                field: "free_bits",
                ..
            })
        ));
        assert!(matches!(
            Objective::new(0.1, 1.1, 0.2),
            Err(ObjectiveError::Invalid {
                field: "kl_balance",
                ..
            })
        ));
        assert!(matches!(
            Objective::new(0.1, 0.8, -0.1),
            Err(ObjectiveError::Invalid {
                field: "kl_scale",
                ..
            })
        ));
        assert!(matches!(
            Objective::new(1e39, 0.8, 0.2),
            Err(ObjectiveError::Invalid {
                field: "free_bits",
                ..
            })
        ));
        assert!(matches!(
            Objective::new(0.1, 0.8, f64::INFINITY),
            Err(ObjectiveError::Invalid {
                field: "kl_scale",
                ..
            })
        ));
    }

    #[test]
    fn objective_rejects_positive_fields_that_underflow_f32() {
        for (objective, field) in [
            (Objective::new(1e-50, 0.8, 0.2), "free_bits"),
            (Objective::new(0.1, 1e-50, 0.2), "kl_balance"),
            (Objective::new(0.1, 0.8, 1e-50), "kl_scale"),
        ] {
            assert!(
                matches!(objective, Err(ObjectiveError::Invalid { field: actual, .. }) if actual == field),
                "{field}: {objective:?}"
            );
        }
        let smallest = f64::from(f32::from_bits(1));
        assert!(Objective::new(smallest, smallest, smallest).is_ok());
        assert!(Objective::new(0.0, 0.0, 0.0).is_ok());
    }
}

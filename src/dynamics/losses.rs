use crate::error::ObjectiveError;
use burn::tensor::Tensor;

/// KL shaping coefficients for one dynamics model training objective.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Objective {
    free_bits: f64,
    kl_balance: f64,
    kl_scale: f64,
}

impl Objective {
    pub fn new(free_bits: f64, kl_balance: f64, kl_scale: f64) -> Result<Self, ObjectiveError> {
        if !free_bits.is_finite() || !(free_bits as f32).is_finite() || free_bits < 0.0 {
            return Err(ObjectiveError::Invalid {
                field: "free_bits",
                reason: "must be finite and nonnegative",
            });
        }
        if !kl_balance.is_finite()
            || !(kl_balance as f32).is_finite()
            || !(0.0..=1.0).contains(&kl_balance)
        {
            return Err(ObjectiveError::Invalid {
                field: "kl_balance",
                reason: "must be finite and in [0, 1]",
            });
        }
        if !kl_scale.is_finite() || !(kl_scale as f32).is_finite() || kl_scale < 0.0 {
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
    pub fn free_bits(self) -> f64 {
        self.free_bits
    }
    pub fn kl_balance(self) -> f64 {
        self.kl_balance
    }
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
pub struct DynamicsLosses {
    pub reconstruction: Tensor<1>,
    pub kl: Tensor<1>,
}
impl DynamicsLosses {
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
}

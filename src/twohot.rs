//! Symlog + two-hot value encoding (a robust value head). The critic
//! predicts a categorical distribution over a fixed grid of bins placed in
//! *symlog* space; a scalar target `y` is encoded as a two-hot vector over its two
//! nearest bins, and the predicted value is read back as `symexp` of the
//! distribution's expected bin coordinate. This decouples value learning from the
//! reward/return magnitude (symlog compresses large values) and turns the
//! regression into a well-behaved classification (cross-entropy on the two-hot
//! target), which is markedly more stable than MSE on a raw scalar.
//!
//! All host-side and deterministic — no RNG, no backend dependence — so it does
//! not perturb the seeded init stream. The differentiable cross-entropy itself is
//! assembled by the caller from `log_softmax(logits)` and the two-hot target
//! tensor built here.

/// `symlog(x) = sign(x) * ln(|x| + 1)` — a smooth, invertible compression that is
/// near-linear around 0 and logarithmic in the tails.
pub fn symlog(x: f32) -> f32 {
    x.signum() * x.abs().ln_1p()
}

/// Inverse of [`symlog`]: `symexp(x) = sign(x) * (exp(|x|) - 1)`.
///
/// The magnitude saturates at `symexp(88.0)` for inputs whose absolute value exceeds `88.0`,
/// keeping the result finite in `f32`.
pub fn symexp(x: f32) -> f32 {
    const MAX_FINITE_INPUT: f32 = 88.0;
    x.signum() * x.abs().min(MAX_FINITE_INPUT).exp_m1()
}

/// A two-hot codec over `bins` evenly-spaced coordinates in symlog space spanning
/// `[-range, range]`.
///
/// `try_new` accepts grids whose indices and coordinates are representable in `f32`,
/// and whose endpoints have a finite inverse symlog. `new` panics when these conditions
/// do not hold.
#[derive(Clone, Debug)]
pub struct Twohot {
    coords: Vec<f32>,
    lo: f32,
    step: f32,
}

/// A two-hot grid cannot be represented by the codec's `f32` arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TwohotError {
    /// The codec needs at least two bins, and `f32` must represent every bin index.
    #[error("two-hot bin count must be between 2 and 2^24")]
    InvalidBins,
    /// The range, grid spacing, coordinates, or inverse symlog is not representable.
    #[error("two-hot grid is not representable with finite inverse symlog")]
    UnrepresentableGrid,
    /// An encoded target was NaN or infinite.
    #[error("two-hot target must be finite")]
    NonFiniteTarget,
    /// The output slice length differs from the codec's bin count.
    #[error("two-hot output has {actual} bins, expected {expected}")]
    OutputLength { expected: usize, actual: usize },
}

pub(crate) const MAX_EXACT_BINS: usize = 1 << 24;

/// Check representability using the same coordinate arithmetic as `Twohot::new`.
/// This runs before the coordinate vector is allocated.
pub(crate) fn validate_grid(bins: usize, range: f32) -> Result<(), TwohotError> {
    if !(2..=MAX_EXACT_BINS).contains(&bins) {
        return Err(TwohotError::InvalidBins);
    }
    if !range.is_finite() || range <= 0.0 || !range.exp_m1().is_finite() {
        return Err(TwohotError::UnrepresentableGrid);
    }

    let lo = -range;
    let hi = range;
    let step = (hi - lo) / (bins as f32 - 1.0);
    if !step.is_finite() || step <= 0.0 {
        return Err(TwohotError::UnrepresentableGrid);
    }

    let mut previous = lo;
    for i in 1..bins {
        let coord = lo + step * i as f32;
        if !coord.is_finite() || coord <= previous {
            return Err(TwohotError::UnrepresentableGrid);
        }
        previous = coord;
    }
    if !previous.abs().exp_m1().is_finite() {
        return Err(TwohotError::UnrepresentableGrid);
    }
    Ok(())
}

impl Twohot {
    /// Construct a codec over a representable, strictly increasing `f32` grid.
    ///
    /// `bins` must be in `2..=2^24`. `range` must be positive and finite, and the
    /// resulting grid coordinates must be finite and strictly increasing. The
    /// upper endpoint must have a finite inverse symlog. [`symexp`] saturates above `88.0`, so
    /// coordinates beyond it (a `range` between `88.0` and the largest accepted value, about
    /// `88.72`) all decode to `symexp(88.0)`.
    ///
    /// # Errors
    ///
    /// Returns [`TwohotError::InvalidBins`] when `bins` is outside `2..=2^24`.
    /// Returns [`TwohotError::UnrepresentableGrid`] when `range` or the resulting
    /// grid cannot be represented by the codec's `f32` arithmetic.
    pub fn try_new(bins: usize, range: f32) -> Result<Self, TwohotError> {
        validate_grid(bins, range)?;
        let lo = -range;
        let hi = range;
        let step = (hi - lo) / (bins as f32 - 1.0);
        let coords = (0..bins).map(|i| lo + step * i as f32).collect();
        Ok(Self { coords, lo, step })
    }

    /// Construct a codec over a representable, strictly increasing `f32` grid.
    ///
    /// # Panics
    ///
    /// Panics if `bins` is outside `2..=2^24`, or if `range` or the resulting
    /// grid cannot be represented by the codec's `f32` arithmetic. See
    /// [`Twohot::try_new`] for the fallible constructor.
    pub fn new(bins: usize, range: f32) -> Self {
        Self::try_new(bins, range).expect("two-hot grid must be representable")
    }

    /// Return the number of bins in this codec's grid.
    pub fn bins(&self) -> usize {
        self.coords.len()
    }

    /// Encode a raw scalar target into a two-hot weight vector (length `bins`,
    /// summing to 1) over the bins straddling `symlog(target)`. `out` must be
    /// pre-zeroed. Targets outside the grid clamp to the edge bin.
    ///
    /// # Errors
    ///
    /// Returns [`TwohotError::NonFiniteTarget`] for a NaN or infinite target and
    /// [`TwohotError::OutputLength`] when `out` is not `bins` long; `out` is untouched in both
    /// cases.
    pub fn encode_into(&self, target: f32, out: &mut [f32]) -> Result<(), TwohotError> {
        let n = self.coords.len();
        if out.len() != n {
            return Err(TwohotError::OutputLength {
                expected: n,
                actual: out.len(),
            });
        }
        if !target.is_finite() {
            return Err(TwohotError::NonFiniteTarget);
        }
        let sy = symlog(target).clamp(self.lo, self.coords[n - 1]);
        let pos = ((sy - self.lo) / self.step).clamp(0.0, (n - 1) as f32);
        let i = pos.floor() as usize;
        if i >= n - 1 {
            out[n - 1] = 1.0;
            return Ok(());
        }
        let frac = pos - i as f32;
        out[i] = 1.0 - frac;
        out[i + 1] = frac;
        Ok(())
    }

    /// Decode a probability vector (softmax of the critic logits, length `bins`)
    /// back to a raw scalar value: `symexp(Σ p_i · coord_i)`. `probs` must be finite, have length
    /// `bins`, and sum to one. This method does not validate finiteness or normalization.
    ///
    /// # Panics
    ///
    /// Panics if `probs` is not `bins` long.
    pub fn decode(&self, probs: &[f32]) -> f32 {
        assert_eq!(
            probs.len(),
            self.coords.len(),
            "probability vector length must match codec bin count"
        );
        let expected_symlog: f32 = probs.iter().zip(&self.coords).map(|(p, c)| p * c).sum();
        symexp(expected_symlog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallible_constructor_rejects_unrepresentable_grids_before_allocation() {
        for (bins, range) in [
            (1, 6.0),
            (2, f32::MAX),
            (2, 89.0),
            (MAX_EXACT_BINS, f32::from_bits(1)),
            (MAX_EXACT_BINS + 1, 6.0),
        ] {
            assert!(
                Twohot::try_new(bins, range).is_err(),
                "bins={bins}, range={range}"
            );
        }
    }

    #[test]
    fn default_reward_grid_keeps_its_existing_encoding() {
        let codec = Twohot::try_new(5, 6.0).unwrap();
        let mut encoded = [0.0; 5];
        codec.encode_into(1.0, &mut encoded).unwrap();
        assert!((encoded[2] - 0.768_950_94).abs() < 1.0e-6);
        assert!((encoded[3] - 0.231_049_06).abs() < 1.0e-6);
        assert_eq!(codec.decode(&[0.0, 0.0, 1.0, 0.0, 0.0]), 0.0);
    }

    #[test]
    fn symexp_saturates_large_finite_inputs() {
        for input in [89.0, f32::MAX, -89.0, -f32::MAX] {
            let output = symexp(input);
            assert!(output.is_finite(), "input={input}, output={output}");
            assert_eq!(output, symexp(input.signum() * 88.0));
        }
    }

    #[test]
    fn encode_into_rejects_non_finite_target() {
        let codec = Twohot::try_new(5, 6.0).unwrap();
        for target in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut encoded = [0.0; 5];
            assert_eq!(
                codec.encode_into(target, &mut encoded),
                Err(TwohotError::NonFiniteTarget)
            );
            assert_eq!(encoded, [0.0; 5]);
        }
        let mut short = [0.0; 4];
        assert_eq!(
            codec.encode_into(1.0, &mut short),
            Err(TwohotError::OutputLength {
                expected: 5,
                actual: 4
            })
        );
        assert_eq!(short, [0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "probability vector length must match codec bin count")]
    fn decode_rejects_a_probability_vector_of_the_wrong_length() {
        let _ = Twohot::new(5, 2.0).decode(&[0.5, 0.5, 0.0, 0.0]);
    }
}

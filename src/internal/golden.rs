//! Exact Flex goldens keyed by floating-point class (test support).
//!
//! Flex runs matrix products through `gemm`, which picks its micro-kernel when first called: FMA on
//! an `x86_64` host that has it, NEON on `aarch64`, scalar code otherwise; the C library picks its
//! `sin`/`exp` variants the same way. Each kernel rounds differently, so reports compare only
//! within a floating-point class. A different class needs its own reviewed golden.
#[cfg(feature = "flex")]
use burn::Tensor;

/// Each element's `f32` bit pattern, for exact comparisons and digests.
#[cfg(feature = "flex")]
pub(crate) fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("test tensors contain f32 data")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The floating-point class of this build on this host.
pub(crate) fn class() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("fma") {
            "x86_64-fma"
        } else {
            "x86_64-scalar"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            "aarch64-neon"
        } else {
            "aarch64-scalar"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        std::env::consts::ARCH
    }
}

/// Asserts that `report` equals the golden recorded for this host's [`class`].
///
/// `goldens` pairs a class with its recorded report. A class without one fails, and so does a
/// mismatch; both print the full report so the run's log carries the values to record or compare.
#[track_caller]
pub(crate) fn assert_report(name: &str, report: &str, goldens: &[(&str, &str)]) {
    use std::fmt::Write as _;

    let class = class();
    let Some((_, expected)) = goldens.iter().find(|(recorded, _)| *recorded == class) else {
        let mut known = String::new();
        for (recorded, _) in goldens {
            write!(known, " {recorded}").expect("writing to a String cannot fail");
        }
        panic!(
            "{name}: no golden recorded for the {class} floating-point class (recorded:{known}); \
             report to record after review:\n{report}"
        );
    };
    assert_eq!(
        report, *expected,
        "{name}: report differs from the {class} golden; full report:\n{report}"
    );
}

#[cfg(test)]
mod tests {
    use super::{assert_report, class};

    #[test]
    fn the_class_matches_the_build_target() {
        assert!(class().starts_with(std::env::consts::ARCH), "{}", class());
    }

    #[test]
    fn a_matching_golden_passes() {
        assert_report("match", "a\n", &[("other", "b\n"), (class(), "a\n")]);
    }

    #[test]
    #[should_panic(expected = "report differs from the")]
    fn a_differing_golden_fails() {
        assert_report("differ", "a\n", &[(class(), "b\n")]);
    }

    #[test]
    #[should_panic(expected = "report to record after review:\na\n")]
    fn an_unrecorded_class_fails_with_the_report() {
        assert_report("unrecorded", "a\n", &[("no-such-class", "a\n")]);
    }
}

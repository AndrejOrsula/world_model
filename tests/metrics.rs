use world_model::metrics;
use world_model::metrics::{SquaredError, SquaredErrorError};

#[test]
fn computes_hand_calculated_mse_and_rmse() {
    let mut errors = SquaredError::new();
    errors.update(2.0, 1.0).unwrap();
    errors.update(1.0, 3.0).unwrap();

    assert_eq!(errors.count(), 2);
    assert_eq!(errors.mse().unwrap(), 2.5);
    assert_eq!(errors.rmse().unwrap(), 2.5_f64.sqrt());
    assert_eq!(
        metrics::mean_squared_error(&[2.0, 1.0], &[1.0, 3.0]).unwrap(),
        2.5
    );
    assert_eq!(
        metrics::root_mean_squared_error(&[2.0, 1.0], &[1.0, 3.0]).unwrap(),
        2.5_f64.sqrt()
    );
}

#[test]
fn merge_matches_single_stream_and_empty_merge_is_identity() {
    let mut left = SquaredError::new();
    left.update(4.0, 1.0).unwrap();
    let mut right = SquaredError::new();
    right.update(3.0, 5.0).unwrap();

    let mut merged = left;
    merged.merge(right).unwrap();
    let mut single = SquaredError::new();
    single.update_slices(&[4.0, 3.0], &[1.0, 5.0]).unwrap();
    assert_eq!(merged, single);

    merged.merge(SquaredError::new()).unwrap();
    assert_eq!(merged, single);
    let mut empty = SquaredError::new();
    empty.merge(single).unwrap();
    assert_eq!(empty, single);
}

#[test]
fn update_count_overflow_leaves_accumulator_unchanged() {
    let mut one = SquaredError::new();
    one.update(0.0, 0.0).unwrap();
    let mut errors = one;
    for _ in 0..63 {
        errors.merge(errors).unwrap();
        errors.merge(one).unwrap();
    }
    assert_eq!(errors.count(), u64::MAX);

    let before = errors;
    assert_eq!(errors.update(0.0, 0.0), Err(SquaredErrorError::Overflow));
    assert_eq!(errors, before);
}

#[test]
fn refuses_empty_and_mismatched_slices() {
    let empty = SquaredError::new();
    assert_eq!(empty.mse(), Err(SquaredErrorError::Empty));
    assert_eq!(empty.rmse(), Err(SquaredErrorError::Empty));
    assert_eq!(
        metrics::mean_squared_error(&[], &[]),
        Err(SquaredErrorError::Empty)
    );
    assert_eq!(
        metrics::mean_squared_error(&[1.0], &[]),
        Err(SquaredErrorError::LengthMismatch {
            predicted: 1,
            target: 0,
        })
    );

    let mut errors = SquaredError::new();
    errors.update(1.0, 1.0).unwrap();
    let before = errors;
    assert_eq!(
        errors.update_slices(&[2.0], &[]),
        Err(SquaredErrorError::LengthMismatch {
            predicted: 1,
            target: 0,
        })
    );
    assert_eq!(errors, before);
}

#[test]
fn rejects_nonfinite_inputs_and_overflow_without_mutation() {
    let mut errors = SquaredError::new();
    errors.update(1.0, 0.0).unwrap();
    let before = errors;
    assert_eq!(
        errors.update(f64::NAN, 0.0),
        Err(SquaredErrorError::NonFiniteInput)
    );
    assert_eq!(
        errors.update(f64::INFINITY, 0.0),
        Err(SquaredErrorError::NonFiniteInput)
    );
    assert_eq!(errors, before);

    assert_eq!(
        errors.update(f64::MAX, -f64::MAX),
        Err(SquaredErrorError::Overflow)
    );
    assert_eq!(errors, before);

    let large_error = f64::MAX.sqrt();
    let mut large = SquaredError::new();
    large.update(large_error, 0.0).unwrap();
    let before = large;
    assert_eq!(large.merge(before), Err(SquaredErrorError::Overflow));
    assert_eq!(large, before);
    assert_eq!(
        metrics::mean_squared_error(&[0.0], &[f64::MAX]),
        Err(SquaredErrorError::Overflow)
    );
}

#[test]
fn squared_error_errors_explain_themselves() {
    for (error, message) in [
        (
            SquaredErrorError::NonFiniteInput,
            "prediction and target must be finite",
        ),
        (
            SquaredErrorError::Overflow,
            "squared-error accumulation overflowed",
        ),
        (
            SquaredErrorError::Empty,
            "cannot compute a mean from zero pairs",
        ),
        (
            SquaredErrorError::LengthMismatch {
                predicted: 2,
                target: 3,
            },
            "prediction length 2 differs from target length 3",
        ),
    ] {
        assert_eq!(error.to_string(), message);
    }
}

// Only the device-ingress tests, which need Flex, poll futures.
#[cfg(feature = "flex")]
mod common;

use world_model::data::{
    ActionSchema, BatchShape, ContinuationConvention, DataLimits, PackedTargetBlock,
    TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::error::DataError;

fn schema() -> ActionSchema {
    ActionSchema::Continuous {
        lower_bounds: vec![-1.0],
        upper_bounds: vec![1.0],
        units: vec!["m/s".to_owned()],
        preprocessing: "identity".to_owned(),
    }
}

fn input(
    valid: Vec<bool>,
    successors: Option<PackedTargetBlock>,
    rewards: Option<PackedTargetBlock>,
    metadata: TransitionMetadata,
) -> TransitionDataInput {
    TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0],
        vec![0.25, -0.5, 0.0],
        valid,
        Some(schema()),
        successors,
        rewards,
        None,
        None,
        metadata,
    )
}

#[test]
fn sparse_reward_does_not_require_successor_and_boundary_metadata_is_atomic() {
    let reward_only = PackedTargetBlock::new(vec![0], 1, vec![2.5]);
    let metadata = TransitionMetadata::new(
        Some(vec![true, false, false]),
        Some(vec![false, false, false]),
        Some(vec![false, true, false]),
        Some(vec![0.1, 0.2, f32::NAN]),
    );
    let batch = ValidatedTransitionBatch::try_from(input(
        vec![true, true, false],
        None,
        Some(reward_only),
        metadata,
    ))
    .unwrap();
    assert!(batch.successors().is_none());
    assert_eq!(batch.rewards().unwrap().indices(), &[0]);
    assert_eq!(batch.valid(), &[true, true, false]);
    assert_eq!(batch.metadata().dt().unwrap()[..2], [0.1, 0.2]);

    let successor_only = ValidatedTransitionBatch::try_from(input(
        vec![true, true, false],
        Some(PackedTargetBlock::new(vec![1], 2, vec![3.0, 4.0])),
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    assert_eq!(successor_only.successors().unwrap().indices(), &[1]);
    assert!(successor_only.rewards().is_none());
    assert!(successor_only.continuations().is_none());

    let partial_metadata = TransitionMetadata::new(Some(vec![false; 3]), None, None, None);
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(
            vec![true, true, false],
            None,
            None,
            partial_metadata
        )),
        Err(DataError::InvalidValue {
            field: "episode_metadata.atomic_group",
            ..
        })
    ));
}

#[test]
fn rejects_interior_padding_and_boundary_without_following_reset() {
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(
            vec![true, false, true],
            None,
            None,
            TransitionMetadata::default()
        )),
        Err(DataError::InvalidValue {
            field: "valid.interior_hole",
            index: 2
        })
    ));

    let boundary = TransitionMetadata::new(
        Some(vec![true, false, false]),
        Some(vec![false, false, false]),
        Some(vec![false, false, false]),
        None,
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(vec![true, true, false], None, None, boundary)),
        Err(DataError::InvalidValue {
            field: "episode_metadata.missing_reset_after_boundary",
            index: 1
        })
    ));
}

#[test]
fn packed_targets_must_be_sorted_unique_and_point_to_valid_rows() {
    let unsorted = PackedTargetBlock::new(vec![1, 0], 2, vec![0.0; 4]);
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(
            vec![true, true, false],
            Some(unsorted),
            None,
            TransitionMetadata::default()
        )),
        Err(DataError::InvalidValue {
            field: "packed_target.indices_sorted_unique_in_range",
            ..
        })
    ));

    let padded = PackedTargetBlock::new(vec![2], 2, vec![0.0; 2]);
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(
            vec![true, true, false],
            Some(padded),
            None,
            TransitionMetadata::default()
        )),
        Err(DataError::InvalidValue {
            field: "packed_target.index_on_valid_transition",
            ..
        })
    ));
}

#[test]
fn continuation_targets_require_and_follow_declared_truncation_convention() {
    let metadata = TransitionMetadata::new(
        Some(vec![false, false, false]),
        Some(vec![true, false, false]),
        Some(vec![false, true, false]),
        None,
    );
    let valid = vec![true, true, false];
    let matching = TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![0.0; 3],
        valid.clone(),
        Some(schema()),
        None,
        None,
        Some(PackedTargetBlock::new(vec![0], 1, vec![1.0])),
        Some(ContinuationConvention::BootstrapAtTruncation),
        metadata.clone(),
    );
    assert!(ValidatedTransitionBatch::try_from(matching).is_ok());

    let mismatch = TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![0.0; 3],
        valid.clone(),
        Some(schema()),
        None,
        None,
        Some(PackedTargetBlock::new(vec![0], 1, vec![0.0])),
        Some(ContinuationConvention::BootstrapAtTruncation),
        metadata.clone(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(mismatch),
        Err(DataError::InvalidValue {
            field: "continuations.boundary_target_mismatch",
            ..
        })
    ));

    let no_convention = TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![0.0; 3],
        valid,
        Some(schema()),
        None,
        None,
        Some(PackedTargetBlock::new(vec![0], 1, vec![1.0])),
        None,
        metadata,
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(no_convention),
        Err(DataError::InvalidValue {
            field: "continuations.missing_convention",
            ..
        })
    ));
}

#[test]
fn validates_action_bounds_and_checks_dimension_products_before_buffer_lengths() {
    let out_of_bounds = TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![1.5, 0.0, 0.0],
        vec![true, true, false],
        Some(schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(out_of_bounds),
        Err(DataError::InvalidValue {
            field: "actions.out_of_bounds",
            index: 0
        })
    ));

    let overflow = TransitionDataInput::new(
        BatchShape::new(usize::MAX, 2, 2, 1),
        vec![],
        vec![],
        vec![],
        Some(schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(overflow),
        Err(DataError::DimensionOverflow {
            field: "batch/steps"
        })
    ));
}

#[test]
fn configured_limits_reject_host_payload_before_value_validation() {
    let input = input(
        vec![true, true, false],
        None,
        None,
        TransitionMetadata::default(),
    );
    let limits = DataLimits::default().with_max_elements(4);
    assert!(matches!(
        ValidatedTransitionBatch::try_from_with_limits(input, limits),
        Err(DataError::Limit {
            what: "transition payload elements"
        })
    ));
}

#[test]
fn requires_action_schema_and_valid_one_hot_encoding() {
    let no_schema = TransitionDataInput::new(
        BatchShape::new(1, 1, 2, 2),
        vec![0.0; 2],
        vec![1.0, 0.0],
        vec![true],
        None,
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(no_schema),
        Err(DataError::InvalidValue {
            field: "missing action_schema",
            ..
        })
    ));

    let bad_one_hot = TransitionDataInput::new(
        BatchShape::new(1, 1, 2, 2),
        vec![0.0; 2],
        vec![1.0, 1.0],
        vec![true],
        Some(ActionSchema::DiscreteOneHot { cardinality: 2 }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(bad_one_hot),
        Err(DataError::InvalidValue {
            field: "actions.one_hot",
            ..
        })
    ));
}

#[test]
fn host_ingress_accepts_one_hot_and_names_exact_boundary_errors() {
    let one_hot = |valid: Vec<bool>, schema: Option<ActionSchema>| {
        TransitionDataInput::new(
            BatchShape::new(1, 1, 2, 2),
            vec![0.0; 2],
            vec![1.0, 0.0],
            valid,
            schema,
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        )
    };
    let accepted = ValidatedTransitionBatch::try_from(one_hot(
        vec![true],
        Some(ActionSchema::DiscreteOneHot { cardinality: 2 }),
    ))
    .unwrap();
    assert_eq!(accepted.actions(), &[1.0, 0.0]);
    assert!(matches!(
        ValidatedTransitionBatch::try_from(one_hot(vec![true], None)),
        Err(DataError::InvalidValue {
            field: "missing action_schema",
            index: 0
        })
    ));

    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(
            vec![false, true, false],
            None,
            None,
            TransitionMetadata::default()
        )),
        Err(DataError::InvalidValue {
            field: "valid.interior_hole",
            index: 1
        })
    ));

    let zero_dt = TransitionMetadata::new(None, None, None, Some(vec![0.1, 0.0, f32::NAN]));
    assert!(matches!(
        ValidatedTransitionBatch::try_from(input(vec![true, true, false], None, None, zero_dt)),
        Err(DataError::InvalidValue {
            field: "dt",
            index: 1
        })
    ));

    let no_convention = TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![0.0; 3],
        vec![true, true, false],
        Some(schema()),
        None,
        None,
        Some(PackedTargetBlock::new(vec![0], 1, vec![1.0])),
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(no_convention),
        Err(DataError::InvalidValue {
            field: "continuations.missing_convention",
            index: 0
        })
    ));
}

#[test]
fn rejects_malformed_continuous_schema_before_indexing_action_bounds() {
    let malformed = TransitionDataInput::new(
        BatchShape::new(1, 1, 2, 1),
        vec![0.0; 2],
        vec![0.0],
        vec![true],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![],
            units: vec!["m/s".to_owned()],
            preprocessing: "identity".to_owned(),
        }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        ValidatedTransitionBatch::try_from(malformed),
        Err(DataError::Shape {
            field: "action_schema.upper_bounds",
            ..
        })
    ));
}

#[cfg(feature = "flex")]
#[test]
fn device_ingress_is_async_and_uses_the_same_host_validation() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{DeviceTransitionDataInput, ValidatedTransitionBatch};

    let device = Device::flex();
    let input = DeviceTransitionDataInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.25, -0.5], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2]), &device),
        Some(schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    let validated = common::block_on(ValidatedTransitionBatch::try_from_device(input)).unwrap();
    assert_eq!(validated.shape(), BatchShape::new(1, 2, 2, 1));
    assert_eq!(validated.valid(), &[true, true]);
}

#[cfg(feature = "flex")]
#[test]
fn device_ingress_requires_a_convention_for_continuation_targets() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{DevicePackedTargetBlock, DeviceTransitionDataInput};

    let device = Device::flex();
    let input = DeviceTransitionDataInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.25, -0.5], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2]), &device),
        Some(schema()),
        None,
        None,
        Some(DevicePackedTargetBlock::new(
            vec![0],
            1,
            Tensor::from_data(TensorData::new(vec![1.0], [1, 1]), &device),
        )),
        None,
        TransitionMetadata::default(),
    );
    assert!(matches!(
        common::block_on(ValidatedTransitionBatch::try_from_device(input)),
        Err(DataError::InvalidValue {
            field: "continuations.missing_convention",
            index: 0
        })
    ));
}

#[cfg(feature = "flex")]
#[test]
fn device_packed_targets_match_host_round_trip_for_all_target_kinds() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{DevicePackedTargetBlock, DeviceTransitionDataInput};

    let device = Device::flex();
    let successors = PackedTargetBlock::new(vec![0], 2, vec![10.0, 11.0]);
    let rewards = PackedTargetBlock::new(vec![1], 1, vec![2.5]);
    let continuations = PackedTargetBlock::new(vec![0], 1, vec![1.0]);
    let host = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 3, 2, 1),
        vec![0.0; 6],
        vec![0.0; 3],
        vec![true, true, false],
        Some(schema()),
        Some(successors),
        Some(rewards),
        Some(continuations),
        Some(ContinuationConvention::BootstrapAtTruncation),
        TransitionMetadata::default(),
    ))
    .unwrap();

    let device_input = || {
        DeviceTransitionDataInput::new(
            Tensor::from_data(TensorData::new(vec![0.0; 6], [1, 3, 2]), &device),
            Tensor::from_data(TensorData::new(vec![0.0; 3], [1, 3, 1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0, 1.0, 0.0], [1, 3]), &device),
            Some(schema()),
            Some(DevicePackedTargetBlock::new(
                vec![0],
                2,
                Tensor::from_data(TensorData::new(vec![10.0, 11.0], [1, 2]), &device),
            )),
            Some(DevicePackedTargetBlock::new(
                vec![1],
                1,
                Tensor::from_data(TensorData::new(vec![2.5], [1, 1]), &device),
            )),
            Some(DevicePackedTargetBlock::new(
                vec![0],
                1,
                Tensor::from_data(TensorData::new(vec![1.0], [1, 1]), &device),
            )),
            Some(ContinuationConvention::BootstrapAtTruncation),
            TransitionMetadata::default(),
        )
    };
    // 12 dense floats + 4 target floats + 2 schema bounds + 3 indices = 21 elements.
    // Float and index storage plus 11 schema string bytes determines the exact byte limit.
    let payload_bytes = 18 * size_of::<f32>() + 3 * size_of::<usize>() + 11;
    let device_batch = common::block_on(ValidatedTransitionBatch::try_from_device_with_limits(
        device_input(),
        DataLimits::new(21, payload_bytes),
    ))
    .unwrap();

    for (name, device_target, host_target) in [
        ("successors", device_batch.successors(), host.successors()),
        ("rewards", device_batch.rewards(), host.rewards()),
        (
            "continuations",
            device_batch.continuations(),
            host.continuations(),
        ),
    ] {
        let device_target = device_target.expect("device target is present");
        let host_target = host_target.expect("host target is present");
        assert_eq!(
            device_target.indices(),
            host_target.indices(),
            "{name} indices"
        );
        assert_eq!(device_target.width(), host_target.width(), "{name} width");
        assert_eq!(
            device_target.values(),
            host_target.values(),
            "{name} values"
        );
    }
    assert_eq!(
        common::block_on(ValidatedTransitionBatch::try_from_device_with_limits(
            device_input(),
            DataLimits::new(20, payload_bytes),
        ))
        .err(),
        Some(DataError::Limit {
            what: "transition payload elements"
        })
    );
    assert_eq!(
        common::block_on(ValidatedTransitionBatch::try_from_device_with_limits(
            device_input(),
            DataLimits::new(21, payload_bytes - 1),
        ))
        .err(),
        Some(DataError::Limit {
            what: "transition payload bytes"
        })
    );
}

#[cfg(feature = "flex")]
#[test]
fn device_packed_target_shape_and_indices_are_checked_before_value_readback() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{DevicePackedTargetBlock, DeviceTransitionDataInput};

    let device = Device::flex();
    let make_input = |successors| {
        DeviceTransitionDataInput::new(
            Tensor::from_data(TensorData::new(vec![0.0; 6], [1, 3, 2]), &device),
            Tensor::from_data(TensorData::new(vec![0.0; 3], [1, 3, 1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0, 1.0, 0.0], [1, 3]), &device),
            Some(schema()),
            successors,
            None,
            None,
            None,
            TransitionMetadata::default(),
        )
    };

    let wrong_width = DevicePackedTargetBlock::new(
        vec![0],
        1,
        Tensor::from_data(TensorData::new(vec![f32::NAN], [1, 1]), &device),
    );
    assert_eq!(
        common::block_on(ValidatedTransitionBatch::try_from_device(make_input(Some(
            wrong_width
        ))))
        .err(),
        Some(DataError::Shape {
            field: "successors",
            expected: vec![2],
            actual: vec![1],
        })
    );

    let wrong_shape = DevicePackedTargetBlock::new(
        vec![0],
        2,
        Tensor::from_data(TensorData::new(vec![f32::NAN], [1, 1]), &device),
    );
    assert_eq!(
        common::block_on(ValidatedTransitionBatch::try_from_device(make_input(Some(
            wrong_shape
        ))))
        .err(),
        Some(DataError::Shape {
            field: "successors",
            expected: vec![1, 2],
            actual: vec![1, 1],
        })
    );

    for (indices, expected_index) in [(vec![2, 0], 1), (vec![1, 1], 1), (vec![3], 0)] {
        let target_rows = indices.len();
        let invalid_indices = DevicePackedTargetBlock::new(
            indices,
            2,
            Tensor::from_data(
                TensorData::new(vec![f32::NAN; target_rows * 2], [target_rows, 2]),
                &device,
            ),
        );
        assert_eq!(
            common::block_on(ValidatedTransitionBatch::try_from_device(make_input(Some(
                invalid_indices
            ))))
            .err(),
            Some(DataError::InvalidValue {
                field: "packed_target.indices_sorted_unique_in_range",
                index: expected_index,
            })
        );
    }
}

#[cfg(feature = "flex")]
#[test]
fn device_packed_target_values_report_exact_non_finite_and_valid_row_errors() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{DevicePackedTargetBlock, DeviceTransitionDataInput};

    let device = Device::flex();
    let make_input = |successors, rewards, continuations| {
        DeviceTransitionDataInput::new(
            Tensor::from_data(TensorData::new(vec![0.0; 6], [1, 3, 2]), &device),
            Tensor::from_data(TensorData::new(vec![0.0; 3], [1, 3, 1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0, 1.0, 0.0], [1, 3]), &device),
            Some(schema()),
            successors,
            rewards,
            continuations,
            Some(ContinuationConvention::BootstrapAtTruncation),
            TransitionMetadata::default(),
        )
    };
    let block = |values: Vec<f32>, width| {
        DevicePackedTargetBlock::new(
            vec![0],
            width,
            Tensor::from_data(TensorData::new(values, [1, width]), &device),
        )
    };

    for (input, error) in [
        (
            make_input(Some(block(vec![0.0, f32::NAN], 2)), None, None),
            DataError::NonFinite {
                field: "successors",
                index: 1,
            },
        ),
        (
            make_input(None, Some(block(vec![f32::INFINITY], 1)), None),
            DataError::NonFinite {
                field: "rewards",
                index: 0,
            },
        ),
        (
            make_input(None, None, Some(block(vec![f32::NAN], 1))),
            DataError::NonFinite {
                field: "continuations",
                index: 0,
            },
        ),
    ] {
        assert_eq!(
            common::block_on(ValidatedTransitionBatch::try_from_device(input)).err(),
            Some(error)
        );
    }

    let padded = DevicePackedTargetBlock::new(
        vec![2],
        2,
        Tensor::from_data(TensorData::new(vec![0.0, 1.0], [1, 2]), &device),
    );
    assert_eq!(
        common::block_on(ValidatedTransitionBatch::try_from_device(make_input(
            Some(padded),
            None,
            None
        )))
        .err(),
        Some(DataError::InvalidValue {
            field: "packed_target.index_on_valid_transition",
            index: 0,
        })
    );
}

#[cfg(feature = "flex")]
#[test]
fn device_ingress_preserves_zero_width_actions_like_host_ingress() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::{
        DeviceTransitionBatchInput, DeviceTransitionDataInput, TransitionBatchInput, ValidatedBatch,
    };

    let device = Device::flex();
    let observations = vec![0.1, 0.2, 0.3, 0.4];
    let empty_schema = || ActionSchema::Continuous {
        lower_bounds: vec![],
        upper_bounds: vec![],
        units: vec![],
        preprocessing: "identity".to_owned(),
    };
    let actions = Tensor::<3>::from_data(TensorData::new(Vec::<f32>::new(), [1, 2, 0]), &device);
    assert_eq!(actions.dims(), [1, 2, 0]);
    let input = DeviceTransitionDataInput::new(
        Tensor::from_data(TensorData::new(observations.clone(), [1, 2, 2]), &device),
        actions.clone(),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2]), &device),
        Some(empty_schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    let device_batch = common::block_on(ValidatedTransitionBatch::try_from_device(input)).unwrap();
    let host_batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 2, 0),
        observations.clone(),
        vec![],
        vec![true, true],
        Some(empty_schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    assert_eq!(device_batch.shape(), BatchShape::new(1, 2, 2, 0));
    assert_eq!(device_batch.shape(), host_batch.shape());
    assert_eq!(device_batch.actions(), &[] as &[f32]);
    assert_eq!(device_batch.observations(), host_batch.observations());

    let legacy = DeviceTransitionBatchInput::new(
        Tensor::from_data(TensorData::new(observations.clone(), [1, 2, 2]), &device),
        actions,
        Tensor::from_data(TensorData::new(vec![0.0, 0.0], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2]), &device),
    );
    let legacy_device = common::block_on(ValidatedBatch::try_from_device(legacy)).unwrap();
    let legacy_host = ValidatedBatch::try_from(TransitionBatchInput::new(
        BatchShape::new(1, 2, 2, 0),
        observations,
        vec![],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![1.0, 1.0],
    ))
    .unwrap();
    assert_eq!(legacy_device.action_dim(), 0);
    assert_eq!(legacy_device.actions(), &[] as &[f32]);
    assert_eq!(legacy_device.batch_size(), legacy_host.batch_size());
    assert_eq!(legacy_device.observations(), legacy_host.observations());
}

#[cfg(feature = "flex")]
#[test]
fn configured_device_limit_rejects_before_async_readback() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::DeviceTransitionDataInput;

    let device = Device::flex();
    let input = DeviceTransitionDataInput::new(
        Tensor::from_data(TensorData::new(vec![0.0; 4], [1, 2, 2]), &device),
        Tensor::from_data(TensorData::new(vec![0.25, -0.5], [1, 2, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0, 1.0], [1, 2]), &device),
        Some(schema()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    let future = ValidatedTransitionBatch::try_from_device_with_limits(
        input,
        DataLimits::default().with_max_bytes(4),
    );
    assert!(matches!(
        common::block_on(future),
        Err(DataError::Limit {
            what: "transition payload bytes"
        })
    ));
}

#[test]
fn zero_dimensions_name_the_first_offending_dimension() {
    // Batch, steps, and observation width are required; action width may be zero.
    let cases = [
        ((0, 3, 2, 1), "batch"),
        ((1, 0, 2, 1), "steps"),
        ((1, 3, 0, 1), "obs_dim"),
        ((1, 0, 0, 0), "steps"),
    ];
    for ((batch, steps, obs_dim, action_dim), field) in cases {
        let input = TransitionDataInput::new(
            BatchShape::new(batch, steps, obs_dim, action_dim),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(schema()),
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        );
        assert_eq!(
            ValidatedTransitionBatch::try_from(input).err(),
            Some(DataError::Shape {
                field,
                expected: vec![1],
                actual: vec![0],
            }),
            "host ingress {batch}x{steps}x{obs_dim}x{action_dim}"
        );
    }
}

#[cfg(feature = "flex")]
#[test]
fn device_zero_dimensions_name_the_first_offending_dimension() {
    use burn::tensor::{Device, Tensor, TensorData};
    use world_model::data::DeviceTransitionDataInput;

    let device = Device::flex();
    let cases = [
        ((0, 2, 2, 1), "batch"),
        ((1, 0, 2, 1), "steps"),
        ((1, 2, 0, 1), "obs_dim"),
    ];
    for ((batch, steps, obs_dim, action_dim), field) in cases {
        let input = DeviceTransitionDataInput::new(
            Tensor::from_data(
                TensorData::new(
                    vec![0.0f32; batch * steps * obs_dim],
                    [batch, steps, obs_dim],
                ),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(
                    vec![0.0f32; batch * steps * action_dim],
                    [batch, steps, action_dim],
                ),
                &device,
            ),
            Tensor::from_data(
                TensorData::new(vec![1.0f32; batch * steps], [batch, steps]),
                &device,
            ),
            Some(schema()),
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        );
        assert_eq!(
            common::block_on(ValidatedTransitionBatch::try_from_device(input)).err(),
            Some(DataError::Shape {
                field,
                expected: vec![1],
                actual: vec![0],
            }),
            "device ingress {batch}x{steps}x{obs_dim}x{action_dim}"
        );
    }
}

#[test]
fn action_schema_semantic_identity_material_is_versioned_and_stable() {
    // Carry checks and saved inference manifests hash this material, so version 1 never changes:
    // bounds by their exact f32 bits, units and preprocessing as UTF-8 hex.
    assert_eq!(
        ActionSchema::DiscreteOneHot { cardinality: 3 }.semantic_identity_material(),
        "discrete_one_hot:v1:3"
    );
    let continuous = ActionSchema::Continuous {
        lower_bounds: vec![-1.0, 0.5],
        upper_bounds: vec![1.0, 2.0],
        units: vec!["m/s".into(), "\u{3bc}s".into()],
        preprocessing: "scale:2".into(),
    };
    assert_eq!(
        continuous.semantic_identity_material(),
        "continuous:v1:2:bf800000:3f800000:3f000000:40000000:6d2f73:cebc73:7363616c653a32"
    );
    // A separator inside a unit stays inside its hex field instead of splitting it.
    let split = ActionSchema::Continuous {
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![1.0, 1.0],
        units: vec!["a".into(), "b".into()],
        preprocessing: "identity".into(),
    };
    let joined = ActionSchema::Continuous {
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![1.0, 1.0],
        units: vec!["a:b".into(), String::new()],
        preprocessing: "identity".into(),
    };
    assert_ne!(
        split.semantic_identity_material(),
        joined.semantic_identity_material()
    );
}

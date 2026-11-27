use world_model::data::{
    ActionSchema, BatchShape, PackedTargetBlock, TransitionDataInput, TransitionMetadata,
    ValidatedTransitionBatch,
};
use world_model::error::DataError;

use super::fixture::{TRANSITIONS, Trajectory};

/// Pack split whole trajectories into successor-aligned transitions. This builder does not window.
pub fn batch(
    data: &[Trajectory],
    ignore_actions: bool,
) -> Result<ValidatedTransitionBatch, DataError> {
    let order = (0..data.len()).collect::<Vec<_>>();
    batch_ordered(data, &order, ignore_actions)
}

/// Pack trajectories in the supplied order, preserving repeated indices.
///
/// Returns `InvalidValue` at the first out-of-range position in `order`.
pub fn batch_ordered(
    data: &[Trajectory],
    order: &[usize],
    ignore_actions: bool,
) -> Result<ValidatedTransitionBatch, DataError> {
    if let Some(index) = order.iter().position(|index| *index >= data.len()) {
        return Err(DataError::InvalidValue {
            field: "fixture trajectory order",
            index,
        });
    }
    let rows = order
        .len()
        .checked_mul(TRANSITIONS)
        .ok_or(DataError::DimensionOverflow {
            field: "fixture rows",
        })?;
    let mut observations = Vec::with_capacity(rows);
    let mut actions = Vec::with_capacity(rows);
    let mut successors = Vec::with_capacity(rows);
    for &trajectory_index in order {
        let trajectory = &data[trajectory_index];
        observations.extend_from_slice(&trajectory.positions[..TRANSITIONS]);
        if ignore_actions {
            actions.extend(std::iter::repeat_n(0.0, TRANSITIONS));
        } else {
            actions.extend_from_slice(&trajectory.controls);
        }
        successors.extend_from_slice(&trajectory.positions[1..=TRANSITIONS]);
    }
    let indices = (0..rows).collect();
    let input = TransitionDataInput::new(
        BatchShape::new(order.len(), TRANSITIONS, 1, 1),
        observations,
        actions,
        vec![true; rows],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![1.0],
            units: vec!["unitless".to_owned()],
            preprocessing: "identity".to_owned(),
        }),
        Some(PackedTargetBlock::new(indices, 1, successors)),
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    ValidatedTransitionBatch::try_from(input)
}

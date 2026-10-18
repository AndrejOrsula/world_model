use world_model::data::{
    BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};

fn main() {
    let input = TransitionDataInput::new(
        BatchShape::new(1, 1, 1, 1),
        vec![0.0],
        vec![0.0],
        vec![true],
        None,
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    let _forged = ValidatedTransitionBatch(input);
}

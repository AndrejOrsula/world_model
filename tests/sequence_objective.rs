#![cfg(feature = "flex")]

use burn::tensor::Device;
use world_model::config::Field;
use world_model::data::{BatchShape, TransitionBatchInput};
use world_model::dynamics::{ConfigInput, Init, Noise, NoiseKey, Objective, StreamId};
use world_model::error::ModelError;

fn config() -> world_model::dynamics::ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(6);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(5);
    ConfigInput::resolve_layers(&[layer]).expect("test model config resolves")
}

fn batch(continues: Vec<f32>) -> world_model::data::ValidatedBatch {
    let steps = continues.len();
    config()
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, steps, 4, 2),
            (0..steps * 4)
                .map(|index| (index as f32 * 0.31).sin())
                .collect(),
            (0..steps)
                .flat_map(|step| {
                    if step % 2 == 0 {
                        [1.0, 0.0]
                    } else {
                        [0.0, 1.0]
                    }
                })
                .collect(),
            (0..steps).map(|step| step as f32 * 0.4 + 0.2).collect(),
            continues,
            vec![1.0; steps],
        ))
        .expect("test batch validates")
}

#[test]
fn stable_sequence_objective_returns_all_five_terms() {
    let device = Device::flex();
    let config = config();
    let model = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(71)))
        .expect("keyed model builds");
    let batch = batch(vec![1.0, 1.0, 0.0]);
    let losses = model
        .sequence_objective_losses(
            &batch,
            &Objective::default(),
            1,
            Noise::Keyed {
                key: NoiseKey::new(72),
                stream: StreamId::new(3),
            },
        )
        .expect("sequence objective succeeds");
    for term in [
        losses.reconstruction,
        losses.reward,
        losses.kl,
        losses.open_loop,
        losses.continuation,
    ] {
        assert_eq!(term.dims(), [1]);
        assert!(
            term.into_data()
                .try_to_vec::<f32>()
                .expect("term reads back as f32")[0]
                .is_finite()
        );
    }
}

#[test]
fn stable_sequence_objective_rejects_a_weighted_row_after_terminal() {
    let device = Device::flex();
    let config = config();
    let model = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(73)))
        .expect("keyed model builds");
    let batch = batch(vec![1.0, 0.0, 1.0]);
    assert!(matches!(
        model.sequence_objective_losses(&batch, &Objective::default(), 1, Noise::Compat),
        Err(ModelError::InvalidInput(
            "legacy sequence window crosses an episode boundary"
        ))
    ));
}

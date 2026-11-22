#![cfg(all(feature = "training", feature = "flex"))]

mod common;

use burn::tensor::{Device, Tensor};
#[cfg(feature = "checkpoint")]
use safetensors::SafeTensors;
#[cfg(feature = "checkpoint")]
use serde_json::Value;
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, PackedTargetBlock, TransitionBatchInput, TransitionDataInput,
    TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{
    ConfigInput, Fitter, Init, Noise, NoiseKey, Objective, Recipe, ResolvedConfig, StreamId,
};
#[cfg(feature = "checkpoint")]
use world_model::error::SnapshotError;
use world_model::error::{FitError, ModelError};
#[cfg(feature = "checkpoint")]
use world_model::snapshot::TrainerCheckpoint;

fn layers() -> ConfigInput {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.n_actions = Field::Set(1);
    layer.action_schema = Field::Set(ActionSchema::Continuous {
        lower_bounds: vec![-1.0],
        upper_bounds: vec![1.0],
        units: vec!["control".into()],
        preprocessing: "identity".into(),
    });
    layer
}

fn config() -> ResolvedConfig {
    ConfigInput::resolve_layers(&[layers()]).expect("training config should resolve")
}

fn batch(with_successors: bool) -> ValidatedTransitionBatch {
    batch_with_units(with_successors, "control")
}

/// [`batch`] with its one action's unit renamed, which changes only the schema identity.
fn batch_with_units(with_successors: bool, unit: &str) -> ValidatedTransitionBatch {
    let successors = with_successors.then(|| {
        PackedTargetBlock::new(vec![0, 1], 4, vec![0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6])
    });
    ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 1),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![0.0, 0.5],
        vec![true, true],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![1.0],
            units: vec![unit.into()],
            preprocessing: "identity".into(),
        }),
        successors,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("training batch should validate")
}

// Only the checkpoint tests restore onto a one-row batch.
#[cfg(feature = "checkpoint")]
fn one_row_batch() -> ValidatedTransitionBatch {
    ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 1, 4, 1),
        vec![0.1, 0.2, 0.3, 0.4],
        vec![0.0],
        vec![true],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![1.0],
            units: vec!["control".into()],
            preprocessing: "identity".into(),
        }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("one row training batch should validate")
}

fn noise(stream: u64) -> Noise {
    Noise::Keyed {
        key: NoiseKey::new(0x1234),
        stream: StreamId::new(stream),
    }
}

/// A fitter with keyed initialization, which leaves Flex's global RNG alone.
fn keyed_fitter(config: ResolvedConfig, device: &Device, key: u64) -> Fitter {
    Fitter::new_with_init(
        config,
        Recipe::default(),
        device,
        Init::Keyed(NoiseKey::new(key)),
    )
    .expect("a resolved configuration should build a keyed fitter")
}

fn action_free_config() -> ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.obs_dim = Field::Set(4);
    layer.n_actions = Field::Set(0);
    ConfigInput::resolve_layers(&[layer]).expect("action-free config should resolve")
}

fn action_free_batch() -> ValidatedTransitionBatch {
    ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 4, 4, 0),
        vec![
            0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7,
        ],
        vec![],
        vec![true, true, true, true],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![],
            upper_bounds: vec![],
            units: vec![],
            preprocessing: "identity".into(),
        }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("action-free transition batch should validate")
}

#[test]
fn action_free_losses_are_finite_and_fitter_updates_all_parameters() {
    // The test compares checkpoint tensor payloads after an optimizer step below; loss and
    // update both use the same zero-width action batch.
    let device = Device::flex().autodiff();
    let config = action_free_config();
    assert_eq!(config.action_dim(), 0);
    let data = action_free_batch();
    let objective = Objective::new(0.0, 0.8, 0.2).unwrap();
    let recipe = Recipe::new(objective);
    let mut fitter = Fitter::new_with_init(
        config.clone(),
        recipe,
        &device,
        Init::Keyed(NoiseKey::new(0xacf0)),
    )
    .unwrap();
    let legacy_batch = config
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, 4, 4, 0),
            data.observations().to_vec(),
            data.actions().to_vec(),
            vec![0.0; 4],
            vec![1.0; 4],
            vec![1.0; 4],
        ))
        .unwrap();
    let loss_model = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(0xacf3)))
        .unwrap();
    let legacy_losses = loss_model
        .losses(&legacy_batch, &objective, noise(0))
        .expect("action-free model losses should evaluate");
    assert!(
        legacy_losses
            .reconstruction
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0]
            .is_finite()
    );
    assert!(legacy_losses.kl.into_data().try_to_vec::<f32>().unwrap()[0].is_finite());
    let losses = fitter
        .model()
        .losses_transitions(&data, &objective, noise(0))
        .expect("action-free losses should evaluate");
    assert!(
        losses
            .reconstruction
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0]
            .is_finite()
    );
    assert!(losses.kl.into_data().try_to_vec::<f32>().unwrap()[0].is_finite());

    #[cfg(feature = "checkpoint")]
    let before = fitter.model().save_checkpoint().unwrap();
    drop(
        fitter
            .step(&data, noise(0))
            .expect("action-free fit step should succeed"),
    );
    assert_eq!(fitter.fit_steps(), 1);
    #[cfg(feature = "checkpoint")]
    {
        let after = fitter.model().save_checkpoint().unwrap();
        let before_tensors = SafeTensors::deserialize(before.weights()).unwrap();
        let after_tensors = SafeTensors::deserialize(after.weights()).unwrap();
        let unchanged = before_tensors
            .names()
            .into_iter()
            .filter(|name| {
                before_tensors.tensor(name).unwrap().data()
                    == after_tensors.tensor(name).unwrap().data()
            })
            .filter(|name| !name.starts_with("reward.") && !name.starts_with("continue_head."))
            .collect::<Vec<_>>();
        assert_eq!(
            unchanged,
            Vec::<&str>::new(),
            "unchanged parameter tensors: {unchanged:?}"
        );
    }
}

#[test]
fn recipe_is_named_versioned_and_rejects_invalid_weights() {
    let recipe = Recipe::controlled_reconstruction_kl_v1(Objective::default());
    assert_eq!(
        recipe.recipe_name(),
        "dynamics_controlled_reconstruction_kl_v1"
    );
    assert_eq!(recipe.recipe_version(), 1);
    assert_eq!(recipe.objective().kl_scale(), 0.2);
    assert!(recipe.clone().with_reconstruction_weight(f32::NAN).is_err());
    assert!(recipe.clone().with_reconstruction_weight(-1.0).is_err());
    assert!(recipe.clone().with_learning_rate(0.0).is_err());
    assert!(recipe.with_learning_rate(f64::INFINITY).is_err());
    let no_loss = Recipe::new(Objective::new(0.1, 0.8, 0.0).unwrap())
        .with_reconstruction_weight(0.0)
        .unwrap();
    assert!(Fitter::new(config(), no_loss, &Device::flex().autodiff()).is_err());
}

#[test]
fn one_step_updates_revision_and_emits_finite_async_report() {
    let device = Device::flex().autodiff();
    let config = config();
    let mut fitter = keyed_fitter(config, &device, 41);
    let previous_revision = fitter.model().revision();
    let outcome = fitter.step(&batch(false), noise(0)).unwrap();
    assert_eq!(fitter.fit_steps(), 1);
    assert_ne!(previous_revision, outcome.revision);
    assert_eq!(outcome.revision, fitter.model().revision());
    let report = common::block_on(outcome.loss_report()).unwrap();
    assert!(report.reconstruction.is_finite());
    assert!(report.kl.is_finite());
    assert!(report.reconstruction >= 0.0);
    assert!(report.kl >= 0.0);
}

#[test]
fn empty_valid_population_fails_before_optimizer_or_revision_changes() {
    let device = Device::flex().autodiff();
    let config = config();
    let empty = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 1),
        vec![0.0; 8],
        vec![0.0; 2],
        vec![false, false],
        Some(ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![1.0],
            units: vec!["control".into()],
            preprocessing: "identity".into(),
        }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    let mut fitter = keyed_fitter(config, &device, 43);
    let revision = fitter.model().revision();
    assert!(fitter.step(&empty, noise(0)).is_err());
    assert_eq!(fitter.fit_steps(), 0);
    assert_eq!(fitter.model().revision(), revision);
}

#[test]
fn v1_ignores_optional_successor_labels() {
    let device = Device::flex().autodiff();
    let config = config();
    let mut without = Fitter::new_with_init(
        config.clone(),
        Recipe::default(),
        &device,
        Init::Keyed(NoiseKey::new(31)),
    )
    .unwrap();
    let mut with = Fitter::new_with_init(
        config,
        Recipe::default(),
        &device,
        Init::Keyed(NoiseKey::new(31)),
    )
    .unwrap();
    let a = without.step(&batch(false), noise(4)).unwrap();
    let b = with.step(&batch(true), noise(4)).unwrap();
    assert_eq!(
        tensor_bits(a.losses.reconstruction),
        tensor_bits(b.losses.reconstruction)
    );
    assert_eq!(tensor_bits(a.losses.kl), tensor_bits(b.losses.kl));
}

#[cfg(feature = "checkpoint")]
#[test]
fn step_changes_active_weights_and_leaves_excluded_heads_unchanged() {
    let device = Device::flex().autodiff();
    let config = config();
    let mut fitter = keyed_fitter(config, &device, 47);
    let before = fitter.model().save_checkpoint().unwrap();
    drop(fitter.step(&batch(false), noise(6)).unwrap());
    let after = fitter.model().save_checkpoint().unwrap();
    assert_ne!(before.weights(), after.weights());

    let before_tensors = SafeTensors::deserialize(before.weights()).unwrap();
    let after_tensors = SafeTensors::deserialize(after.weights()).unwrap();
    let mut saw_reward = false;
    let mut saw_continue = false;
    for name in before_tensors.names() {
        let excluded = if name.contains("continue_head") {
            saw_continue = true;
            true
        } else if name.contains("reward") {
            saw_reward = true;
            true
        } else {
            false
        };
        if excluded {
            assert_eq!(
                before_tensors.tensor(name).unwrap().data(),
                after_tensors.tensor(name).unwrap().data(),
                "excluded head changed: {name}"
            );
        }
    }
    assert!(saw_reward, "reward head weights were not inspected");
    assert!(saw_continue, "continuation head weights were not inspected");
}

fn tensor_bits(tensor: Tensor<1>) -> Vec<u32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data should convert to f32")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn prepared_batches_fit_bit_for_bit_like_uploaded_batches() {
    let device = Device::flex().autodiff();
    let fitter = || {
        Fitter::new_with_init(
            config(),
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(77)),
        )
        .unwrap()
    };
    let (mut uploaded, mut prepared) = (fitter(), fitter());
    let data = batch(false);
    // Uploaded once and reused for every step, as across epochs.
    let reused = prepared.model().prepare_transitions(&data).unwrap();
    assert_eq!(
        (reused.batch_size(), reused.steps(), reused.valid_rows()),
        (1, 2, 2)
    );
    for step in 0..4 {
        let a = uploaded.step(&data, noise(step)).unwrap();
        let b = prepared.step_prepared(&reused, noise(step)).unwrap();
        assert_eq!(
            tensor_bits(a.losses.reconstruction),
            tensor_bits(b.losses.reconstruction)
        );
        assert_eq!(tensor_bits(a.losses.kl), tensor_bits(b.losses.kl));
    }
    assert_eq!(prepared.fit_steps(), 4);
    let objective = Objective::default();
    let direct = uploaded
        .model()
        .losses_transitions(&data, &objective, noise(9))
        .unwrap();
    let cached = prepared
        .model()
        .losses_prepared(&reused, &objective, noise(9))
        .unwrap();
    assert_eq!(
        tensor_bits(direct.reconstruction),
        tensor_bits(cached.reconstruction)
    );
    assert_eq!(tensor_bits(direct.kl), tensor_bits(cached.kl));
}

#[test]
fn prepared_batches_reject_other_widths_and_devices() {
    let device = Device::flex().autodiff();
    let mut fitter = keyed_fitter(config(), &device, 53);
    let revision = fitter.model().revision();
    let mut layer = ConfigInput::default();
    layer.obs_dim = Field::Set(5);
    let wider = ConfigInput::resolve_layers(&[layer])
        .unwrap()
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(59)))
        .unwrap();
    assert!(wider.prepare_transitions(&batch(false)).is_err());

    let inference = config()
        .build_model_with_init(&Device::flex(), Init::Keyed(NoiseKey::new(61)))
        .unwrap();
    let elsewhere = inference.prepare_transitions(&batch(false)).unwrap();
    assert!(fitter.step_prepared(&elsewhere, noise(0)).is_err());

    // Same widths and device, different action schema: refused as a schema mismatch.
    let mut volt_schema = ConfigInput::default();
    volt_schema.action_schema = Field::Set(ActionSchema::Continuous {
        lower_bounds: vec![-1.0],
        upper_bounds: vec![1.0],
        units: vec!["volt".into()],
        preprocessing: "identity".into(),
    });
    let volts = ConfigInput::resolve_layers(&[layers(), volt_schema])
        .unwrap()
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(67)))
        .unwrap();
    let other_schema = volts
        .prepare_transitions(&batch_with_units(false, "volt"))
        .unwrap();
    assert!(matches!(
        fitter.step_prepared(&other_schema, noise(0)),
        Err(FitError::Model(ModelError::InvalidInput(
            "action schema does not match model identity"
        )))
    ));
    assert_eq!(fitter.fit_steps(), 0);
    assert_eq!(fitter.model().revision(), revision);
}

#[cfg(feature = "checkpoint")]
#[test]
fn trainer_checkpoint_restores_optimizer_recipe_and_keyed_next_step() {
    use world_model::snapshot::{RngSnapshot, SnapshotLimits, StreamCursor, TrainerStream};

    let device = Device::flex().autodiff();
    let config = config();
    let recipe = Recipe::default();
    let mut uninterrupted = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(73)),
    )
    .unwrap();
    let mut split = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(73)),
    )
    .unwrap();
    let data = batch(false);
    for step in 0..3 {
        drop(uninterrupted.step(&data, noise(step)).unwrap());
        drop(split.step(&data, noise(step)).unwrap());
    }
    let rng = RngSnapshot::try_new(
        NoiseKey::new(0x1234),
        vec![StreamCursor::new(
            TrainerStream::Minibatch,
            StreamId::new(91),
            3,
        )],
    )
    .unwrap();
    let (inference, trainer) = split.save_trainer(Some(&rng)).unwrap();
    let mut inconsistent: Value = serde_json::from_str(trainer.manifest_json()).unwrap();
    inconsistent["progress"]["fit_steps"] = serde_json::json!(0);
    assert!(
        TrainerCheckpoint::from_parts(
            serde_json::to_string(&inconsistent).unwrap(),
            trainer.optimizer_bytes().to_vec(),
            SnapshotLimits::default(),
        )
        .is_err()
    );
    let different_recipe = Recipe::default().with_learning_rate(0.002).unwrap();
    assert!(matches!(
        Fitter::restore(
            config.clone(),
            different_recipe,
            &device,
            inference.clone(),
            trainer.clone(),
            SnapshotLimits::default(),
        ),
        Err(SnapshotError::RecipeMismatch)
    ));
    let (mut resumed, restored_rng) = Fitter::restore(
        config,
        recipe,
        &device,
        inference.clone(),
        trainer.clone(),
        SnapshotLimits::default(),
    )
    .unwrap();
    assert_eq!(resumed.fit_steps(), 3);
    assert_eq!(restored_rng, Some(rng));

    for step in 3..6 {
        let full = uninterrupted.step(&data, noise(step)).unwrap();
        let next = resumed.step(&data, noise(step)).unwrap();
        assert_eq!(
            tensor_bits(full.losses.reconstruction),
            tensor_bits(next.losses.reconstruction)
        );
        assert_eq!(tensor_bits(full.losses.kl), tensor_bits(next.losses.kl));
    }
    let (full_weights, _) = uninterrupted.save_trainer(None).unwrap();
    let (resumed_weights, _) = resumed.save_trainer(None).unwrap();
    assert_eq!(full_weights.weights(), resumed_weights.weights());
}

#[cfg(feature = "checkpoint")]
#[test]
fn action_free_trainer_checkpoint_restores_next_step_exactly() {
    use world_model::snapshot::SnapshotLimits;

    let device = Device::flex().autodiff();
    let config = action_free_config();
    let data = action_free_batch();
    let recipe = Recipe::default();
    let mut uninterrupted = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(0xacf2)),
    )
    .unwrap();
    let mut split = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(0xacf2)),
    )
    .unwrap();
    drop(uninterrupted.step(&data, noise(0)).unwrap());
    drop(split.step(&data, noise(0)).unwrap());
    let (inference, trainer) = split.save_trainer(None).unwrap();
    let (mut resumed, restored_rng) = Fitter::restore(
        config,
        recipe,
        &device,
        inference.clone(),
        trainer.clone(),
        SnapshotLimits::default(),
    )
    .unwrap();
    assert_eq!(resumed.fit_steps(), 1);
    assert_eq!(restored_rng, None);
    let full = uninterrupted.step(&data, noise(1)).unwrap();
    let next = resumed.step(&data, noise(1)).unwrap();
    assert_eq!(
        tensor_bits(full.losses.reconstruction),
        tensor_bits(next.losses.reconstruction)
    );
    assert_eq!(tensor_bits(full.losses.kl), tensor_bits(next.losses.kl));
    let (full_inference, _) = uninterrupted.save_trainer(None).unwrap();
    let (resumed_inference, _) = resumed.save_trainer(None).unwrap();
    assert_eq!(full_inference.weights(), resumed_inference.weights());
}

#[cfg(feature = "checkpoint")]
#[test]
fn trainer_restore_tracks_parameters_for_each_enabled_loss_term() {
    use world_model::snapshot::SnapshotLimits;

    let device = Device::flex().autodiff();
    let config = config();
    let data = batch(false);
    for (reconstruction_weight, kl_scale) in [(1.0, 0.0), (0.0, 0.2)] {
        let recipe = Recipe::new(Objective::new(0.1, 0.8, kl_scale).unwrap())
            .with_reconstruction_weight(reconstruction_weight)
            .unwrap();
        let mut uninterrupted = Fitter::new_with_init(
            config.clone(),
            recipe.clone(),
            &device,
            Init::Keyed(NoiseKey::new(101)),
        )
        .unwrap();
        let mut split = Fitter::new_with_init(
            config.clone(),
            recipe.clone(),
            &device,
            Init::Keyed(NoiseKey::new(101)),
        )
        .unwrap();
        let (initial, _) = uninterrupted.save_trainer(None).unwrap();
        drop(uninterrupted.step(&data, noise(0)).unwrap());
        drop(split.step(&data, noise(0)).unwrap());
        let (inference, trainer) = split.save_trainer(None).unwrap();
        let (mut resumed, _) = Fitter::restore(
            config.clone(),
            recipe,
            &device,
            inference,
            trainer,
            SnapshotLimits::default(),
        )
        .unwrap();
        drop(uninterrupted.step(&data, noise(1)).unwrap());
        drop(resumed.step(&data, noise(1)).unwrap());
        let (full, _) = uninterrupted.save_trainer(None).unwrap();
        let (restored, _) = resumed.save_trainer(None).unwrap();
        // Parity is meaningful only if this loss term moved the weights at all.
        assert_ne!(
            initial.weights(),
            full.weights(),
            "recipe (reconstruction {reconstruction_weight}, kl {kl_scale}) updated no weight"
        );
        assert_eq!(full.weights(), restored.weights());
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn one_row_trainer_checkpoint_resumes_before_gru_has_optimizer_state() {
    use world_model::snapshot::SnapshotLimits;

    let device = Device::flex().autodiff();
    let config = config();
    let recipe = Recipe::default();
    let mut uninterrupted = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(151)),
    )
    .unwrap();
    let mut split = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(151)),
    )
    .unwrap();
    let singleton = one_row_batch();
    drop(uninterrupted.step(&singleton, noise(0)).unwrap());
    drop(split.step(&singleton, noise(0)).unwrap());

    let (inference, trainer) = split.save_trainer(None).unwrap();
    let mut missing_slot_manifest: Value = serde_json::from_str(trainer.manifest_json()).unwrap();
    let parameter_paths = missing_slot_manifest["optimizer"]["parameter_paths"]
        .as_array_mut()
        .unwrap();
    assert!(parameter_paths.len() > 1);
    parameter_paths.remove(0);
    let missing_slot = TrainerCheckpoint::from_parts(
        serde_json::to_string(&missing_slot_manifest).unwrap(),
        trainer.optimizer_bytes().to_vec(),
        SnapshotLimits::default(),
    )
    .unwrap();
    assert!(
        Fitter::restore(
            config.clone(),
            recipe.clone(),
            &device,
            inference.clone(),
            missing_slot,
            SnapshotLimits::default(),
        )
        .is_err()
    );
    let (mut resumed, _) = Fitter::restore(
        config,
        recipe,
        &device,
        inference,
        trainer,
        SnapshotLimits::default(),
    )
    .unwrap();

    let sequence = batch(false);
    let full = uninterrupted.step(&sequence, noise(1)).unwrap();
    let next = resumed.step(&sequence, noise(1)).unwrap();
    assert_eq!(
        tensor_bits(full.losses.reconstruction),
        tensor_bits(next.losses.reconstruction)
    );
    assert_eq!(tensor_bits(full.losses.kl), tensor_bits(next.losses.kl));
    let (full_weights, _) = uninterrupted.save_trainer(None).unwrap();
    let (resumed_weights, _) = resumed.save_trainer(None).unwrap();
    assert_eq!(full_weights.weights(), resumed_weights.weights());
}

#[cfg(feature = "checkpoint")]
#[test]
fn overflowing_finite_batch_is_rejected_without_mutation() {
    let device = Device::flex().autodiff();
    let huge = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 1),
        vec![f32::MAX / 2.0; 8],
        vec![0.0; 2],
        vec![true; 2],
        Some(config().action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap();
    for mode in 0..5 {
        let mut fitter = Fitter::new_with_init(
            config(),
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(71)),
        )
        .unwrap();
        drop(fitter.step(&batch(false), noise(0)).unwrap());
        let before = fitter.save_trainer(None).unwrap();
        let revision = fitter.model().revision();
        let prepared = fitter.model().prepare_transitions(&huge).unwrap();
        let result = match mode {
            0 => fitter.step(&huge, noise(1)),
            1 => fitter.step_checked(&huge, noise(1)),
            2 => fitter.step_prepared(&prepared, noise(1)),
            3 => common::block_on(fitter.step_checked_async(&huge, noise(1))),
            _ => common::block_on(fitter.step_prepared_checked_async(&prepared, noise(1))),
        };
        assert!(
            matches!(result, Err(FitError::NonFiniteTotal)),
            "non-finite weighted total was accepted: {result:?}"
        );
        assert_eq!(fitter.fit_steps(), 1);
        assert_eq!(fitter.model().revision(), revision);
        let after = fitter.save_trainer(None).unwrap();
        assert_eq!(before.0.weights(), after.0.weights());
        assert_eq!(before.1.optimizer_bytes(), after.1.optimizer_bytes());
        assert_eq!(before.1.manifest_json(), after.1.manifest_json());
        drop(fitter.step_checked(&batch(false), noise(1)).unwrap());
        assert_eq!(fitter.fit_steps(), 2);
    }
}

#[test]
fn checked_async_and_prepared_updates_match_sync() {
    let device = Device::flex().autodiff();
    let create = || {
        Fitter::new_with_init(
            config(),
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(57)),
        )
        .unwrap()
    };
    let (mut sync, mut asynchronous, mut prepared) = (create(), create(), create());
    let data = batch(false);
    let uploaded = prepared.model().prepare_transitions(&data).unwrap();
    for stream in 0..3 {
        let previous = asynchronous.model().revision();
        let a = sync.step_checked(&data, noise(stream)).unwrap();
        let b = common::block_on(asynchronous.step_checked_async(&data, noise(stream))).unwrap();
        let c = common::block_on(prepared.step_prepared_checked_async(&uploaded, noise(stream)))
            .unwrap();
        assert_ne!(previous, b.revision);
        assert_eq!(asynchronous.model().revision(), b.revision);
        assert_eq!(asynchronous.fit_steps(), stream + 1);
        let report = common::block_on(a.loss_report()).unwrap();
        assert_eq!(report, common::block_on(b.loss_report()).unwrap());
        assert_eq!(report, common::block_on(c.loss_report()).unwrap());
        #[cfg(feature = "checkpoint")]
        {
            let weights = sync.model().save_checkpoint().unwrap();
            assert_eq!(
                weights.weights(),
                asynchronous.model().save_checkpoint().unwrap().weights()
            );
            assert_eq!(
                weights.weights(),
                prepared.model().save_checkpoint().unwrap().weights()
            );
        }
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn dropping_unpolled_checked_futures_preserves_populated_trainer() {
    let device = Device::flex().autodiff();
    let mut fitter = Fitter::new_with_init(
        config(),
        Recipe::default(),
        &device,
        Init::Keyed(NoiseKey::new(57)),
    )
    .unwrap();
    let data = batch(false);
    drop(fitter.step(&data, noise(0)).unwrap());
    let uploaded = fitter.model().prepare_transitions(&data).unwrap();
    let before = fitter.save_trainer(None).unwrap();
    let revision = fitter.model().revision();
    drop(fitter.step_checked_async(&data, noise(1)));
    drop(fitter.step_prepared_checked_async(&uploaded, noise(1)));
    assert_eq!(fitter.fit_steps(), 1);
    assert_eq!(fitter.model().revision(), revision);
    let after = fitter.save_trainer(None).unwrap();
    assert_eq!(before.0.weights(), after.0.weights());
    assert_eq!(before.1.optimizer_bytes(), after.1.optimizer_bytes());
    assert_eq!(before.1.manifest_json(), after.1.manifest_json());
}

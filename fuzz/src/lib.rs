//! Shared fixtures and input decoding for the snapshot fuzz targets.
//!
//! Each target starts from a valid snapshot and applies the fuzzer's edits, resealing the payload
//! digests the edits would otherwise break, so inputs reach the parsers and loaders behind the
//! integrity checks instead of stopping at a digest mismatch. Any panic is a finding; typed errors
//! are the expected outcome for a damaged snapshot.

use burn::tensor::{Device, Tensor};
use serde_json::{Number, Value};
use sha2::{Digest, Sha256};
use world_model::config::Field;
use world_model::data::{
    BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{
    ConfigInput, Fitter, Init, Model, Noise, NoiseKey, Recipe, ResolvedConfig, StreamId,
};
use world_model::snapshot::{
    Checkpoint, RngSnapshot, SnapshotLimits, StreamCursor, TrainerCheckpoint, TrainerStream,
};

const SEED: u64 = 0x00f0_22ed;

/// Most edit records one input applies, which bounds the work per run.
const MAX_BYTE_EDITS: usize = 64;
const MAX_JSON_EDITS: usize = 8;

/// Lowercase hex SHA-256 of `bytes`, as snapshot manifests record it.
pub fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Apply 4-byte edit records `[op, offset_lo, offset_hi, value]` to `bytes`. `op % 4` selects
/// overwrite, insert, remove or truncate; offsets wrap to the current length.
pub fn apply_byte_edits(bytes: &mut Vec<u8>, input: &[u8]) {
    for &[op, low, high, value] in input.as_chunks::<4>().0.iter().take(MAX_BYTE_EDITS) {
        let offset = usize::from(u16::from_le_bytes([low, high]));
        let len = bytes.len();
        match op % 4 {
            0 if len > 0 => bytes[offset % len] = value,
            1 => bytes.insert(offset % (len + 1), value),
            2 if len > 0 => {
                bytes.remove(offset % len);
            }
            3 => bytes.truncate(offset % (len + 1)),
            _ => {}
        }
    }
}

/// Every JSON pointer in `value`, parents before children, in document order.
fn pointers(value: &Value, prefix: &str, out: &mut Vec<String>) {
    out.push(prefix.to_owned());
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let key = key.replace('~', "~0").replace('/', "~1");
                pointers(child, &format!("{prefix}/{key}"), out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                pointers(child, &format!("{prefix}/{index}"), out);
            }
        }
        _ => {}
    }
}

/// Remove the member or element `pointer` names; the root cannot be removed.
fn remove(value: &mut Value, pointer: &str) {
    let Some((parent, last)) = pointer.rsplit_once('/') else {
        return;
    };
    match value.pointer_mut(parent) {
        Some(Value::Object(map)) => {
            map.remove(&last.replace("~1", "/").replace("~0", "~"));
        }
        Some(Value::Array(items)) => {
            if let Ok(index) = last.parse::<usize>()
                && index < items.len()
            {
                items.remove(index);
            }
        }
        _ => {}
    }
}

/// Apply 11-byte typed edit records `[selector_lo, selector_hi, kind, payload; 8]` to a JSON
/// manifest. The selector picks any node, the root included; `kind % 8` replaces it with null, a
/// boolean, an `i64`, a `u64`, an `f64` (null when not finite), a short string, removes it, or
/// wraps it in an array.
pub fn apply_json_edits(manifest: &mut Value, input: &[u8]) {
    for &[low, high, kind, ref payload @ ..] in
        input.as_chunks::<11>().0.iter().take(MAX_JSON_EDITS)
    {
        let payload: [u8; 8] = *payload;
        let mut paths = Vec::new();
        pointers(manifest, "", &mut paths);
        let path = &paths[usize::from(u16::from_le_bytes([low, high])) % paths.len()];
        let replacement = match kind % 8 {
            0 => Value::Null,
            1 => Value::Bool(payload[0] & 1 == 1),
            2 => Value::from(i64::from_le_bytes(payload)),
            3 => Value::from(u64::from_le_bytes(payload)),
            4 => Number::from_f64(f64::from_le_bytes(payload)).map_or(Value::Null, Value::Number),
            5 => Value::String(String::from_utf8_lossy(&payload).into_owned()),
            6 => {
                remove(manifest, path);
                continue;
            }
            _ => Value::Array(vec![manifest.pointer(path).cloned().unwrap_or(Value::Null)]),
        };
        if let Some(slot) = manifest.pointer_mut(path) {
            *slot = replacement;
        }
    }
}

fn small_config() -> ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(6);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    ConfigInput::resolve_layers(&[layer]).expect("fuzz config resolves")
}

fn parse(manifest: &str) -> Value {
    serde_json::from_str(manifest).expect("fixture manifest is JSON")
}

/// A valid inference snapshot of a small keyed model on Flex.
pub struct InferenceFixture {
    /// Configuration the model was built from, which `Model::load_checkpoint` needs.
    pub config: ResolvedConfig,
    /// Non-autodiff Flex device the model was built and reloaded on.
    pub device: Device,
    /// Parsed snapshot manifest; its `weights_sha256` member is the [`digest`] of `weights`.
    pub manifest: Value,
    /// SafeTensors weight bytes; a target that edits them reseals `weights_sha256` in `manifest`.
    pub weights: Vec<u8>,
}

/// Build the inference fixture and prove that its unedited, re-serialized parts load.
///
/// # Panics
///
/// Panics if the configuration does not resolve, the model fails to build or save, the
/// manifest is not JSON, or the re-serialized manifest and weights fail to parse or load.
pub fn inference_fixture() -> InferenceFixture {
    let config = small_config();
    let device = Device::flex();
    let checkpoint = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(SEED)))
        .expect("fixture model builds")
        .save_checkpoint()
        .expect("fixture checkpoint saves");
    let fixture = InferenceFixture {
        manifest: parse(checkpoint.manifest_json()),
        weights: checkpoint.weights().to_vec(),
        config,
        device,
    };
    let reloaded = Checkpoint::from_parts(fixture.manifest.to_string(), fixture.weights.clone())
        .expect("re-serialized fixture parts are valid");
    Model::load_checkpoint(&fixture.config, &fixture.device, reloaded)
        .expect("re-serialized fixture loads");
    fixture
}

/// A valid one-step trainer snapshot and its inference snapshot on autodiff Flex.
pub struct TrainerFixture {
    /// Configuration the fitter was built from, which `Fitter::restore` needs.
    pub config: ResolvedConfig,
    /// Default recipe the fitter trained with, which `Fitter::restore` needs.
    pub recipe: Recipe,
    /// Autodiff Flex device; call [`sweep_autodiff_orphans`] on it after each restore.
    pub device: Device,
    /// Inference snapshot saved with the trainer snapshot, passed to `Fitter::restore` with it.
    pub inference: Checkpoint,
    /// Parsed trainer manifest; its `optimizer.len` and `optimizer.sha256` members record the
    /// length and [`digest`] of `optimizer`.
    pub manifest: Value,
    /// Burnpack optimizer-state bytes; a target that edits them reseals `optimizer.len` and
    /// `optimizer.sha256` in `manifest`.
    pub optimizer: Vec<u8>,
}

/// Free the autodiff graph entries of parameters dropped without a backward pass.
///
/// Burn 0.22.1 removes orphaned graph entries only inside `backward()`
/// (`burn-autodiff` `runtime/graph.rs`, `GraphCleaner::cleanup_orphaned_entries`), so every
/// model restored on an autodiff device and dropped untrained keeps about 36 KiB until the next
/// backward pass anywhere. One tiny backward pass per run keeps the fuzzer's memory flat.
pub fn sweep_autodiff_orphans(device: &Device) {
    drop(
        Tensor::<1>::zeros([1], device)
            .require_grad()
            .sum()
            .backward(),
    );
}

/// Build the trainer fixture and prove that its unedited, re-serialized parts restore.
///
/// # Panics
///
/// Panics if the configuration does not resolve, the fitter fails to initialize, the batch
/// fails validation, the training step, RNG snapshot or save fails, the manifest is not JSON,
/// or the re-serialized trainer parts fail to parse or restore.
pub fn trainer_fixture() -> TrainerFixture {
    let config = small_config();
    let recipe = Recipe::default();
    let device = Device::flex().autodiff();
    let mut fitter = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(SEED)),
    )
    .expect("fixture fitter initializes");
    let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![0.0, 0.5, -0.5, 1.0],
        vec![true, true],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("fixture batch validates");
    let noise = Noise::Keyed {
        key: NoiseKey::new(SEED),
        stream: StreamId::new(1),
    };
    drop(fitter.step(&batch, noise).expect("fixture step succeeds"));
    let rng = RngSnapshot::try_new(
        NoiseKey::new(SEED),
        vec![StreamCursor::new(
            TrainerStream::Minibatch,
            StreamId::new(2),
            1,
        )],
    )
    .expect("fixture RNG snapshot validates");
    let (inference, trainer) = fitter
        .save_trainer(Some(&rng))
        .expect("trainer snapshot saves");
    let fixture = TrainerFixture {
        manifest: parse(trainer.manifest_json()),
        optimizer: trainer.optimizer_bytes().to_vec(),
        inference,
        config,
        recipe,
        device,
    };
    let reloaded = TrainerCheckpoint::from_parts(
        fixture.manifest.to_string(),
        fixture.optimizer.clone(),
        SnapshotLimits::default(),
    )
    .expect("re-serialized trainer parts are valid");
    Fitter::restore(
        fixture.config.clone(),
        fixture.recipe.clone(),
        &fixture.device,
        fixture.inference.clone(),
        reloaded,
        SnapshotLimits::default(),
    )
    .expect("re-serialized trainer fixture restores");
    fixture
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_edits_wrap_offsets_and_cover_every_operation() {
        let mut bytes = vec![1, 2, 3];
        apply_byte_edits(
            &mut bytes,
            &[0, 4, 0, 9, 1, 0, 0, 7, 2, 1, 0, 0, 3, 3, 0, 0],
        );
        // Overwrite index 4 % 3 = 1, insert 7 at 0, remove index 1, truncate to 3 % 4 = 3.
        assert_eq!(bytes, vec![7, 9, 3]);
        let mut empty = Vec::new();
        apply_byte_edits(&mut empty, &[0, 0, 0, 1, 2, 0, 0, 0]);
        assert!(empty.is_empty());
    }

    #[test]
    fn json_edits_replace_remove_and_escape_pointers() {
        let mut manifest = serde_json::json!({"a/b": 1, "c": [true, false]});
        // Pointers in order: "", "/a~1b", "/c", "/c/0", "/c/1".
        apply_json_edits(&mut manifest, &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        apply_json_edits(&mut manifest, &[3, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(manifest, serde_json::json!({"a/b": null, "c": [false]}));
        apply_json_edits(&mut manifest, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(manifest, Value::Null);
    }

    #[test]
    fn fixtures_load_unedited() {
        let inference = inference_fixture();
        assert_eq!(
            inference.manifest["weights_sha256"],
            digest(&inference.weights)
        );
        let trainer = trainer_fixture();
        assert_eq!(
            trainer.manifest["optimizer"]["sha256"],
            digest(&trainer.optimizer)
        );
        sweep_autodiff_orphans(&trainer.device);
    }
}

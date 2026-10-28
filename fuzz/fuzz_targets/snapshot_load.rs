//! Inference snapshot load: fuzzer edits to a valid checkpoint's weights (digest resealed) or
//! manifest, through `Checkpoint::from_parts` and `Model::load_checkpoint`.
#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use world_model::dynamics::Model;
use world_model::snapshot::Checkpoint;
use world_model_fuzz::{
    InferenceFixture, apply_byte_edits, apply_json_edits, digest, inference_fixture,
};

static FIXTURE: OnceLock<InferenceFixture> = OnceLock::new();

fuzz_target!(|data: &[u8]| {
    let fixture = FIXTURE.get_or_init(inference_fixture);
    let Some((&mode, edits)) = data.split_first() else {
        return;
    };
    let mut manifest = fixture.manifest.clone();
    let mut weights = fixture.weights.clone();
    let text = match mode % 4 {
        // SafeTensors header or tensor bytes, with the weights digest resealed.
        0 => {
            apply_byte_edits(&mut weights, edits);
            manifest["weights_sha256"] = digest(&weights).into();
            manifest.to_string()
        }
        // Typed manifest values.
        1 => {
            apply_json_edits(&mut manifest, edits);
            manifest.to_string()
        }
        // Raw manifest bytes.
        2 => {
            let mut bytes = manifest.to_string().into_bytes();
            apply_byte_edits(&mut bytes, edits);
            String::from_utf8_lossy(&bytes).into_owned()
        }
        // Arbitrary manifest text beside the valid weights.
        _ => String::from_utf8_lossy(edits).into_owned(),
    };
    if let Ok(checkpoint) = Checkpoint::from_parts(text, weights) {
        let _ = Model::load_checkpoint(&fixture.config, &fixture.device, checkpoint);
    }
});

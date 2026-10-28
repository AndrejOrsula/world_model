//! Trainer snapshot restore: fuzzer edits to a valid trainer checkpoint's optimizer record
//! (length and digest resealed) or manifest, through `TrainerCheckpoint::from_parts` and
//! `Fitter::restore` beside the matching inference checkpoint.
#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use world_model::dynamics::Fitter;
use world_model::snapshot::{SnapshotLimits, TrainerCheckpoint};
use world_model_fuzz::{
    TrainerFixture, apply_byte_edits, apply_json_edits, digest, sweep_autodiff_orphans,
    trainer_fixture,
};

static FIXTURE: OnceLock<TrainerFixture> = OnceLock::new();

fuzz_target!(|data: &[u8]| {
    let fixture = FIXTURE.get_or_init(trainer_fixture);
    let Some((&mode, edits)) = data.split_first() else {
        return;
    };
    let mut manifest = fixture.manifest.clone();
    let mut optimizer = fixture.optimizer.clone();
    let text = match mode % 3 {
        // Burnpack optimizer bytes, with the recorded length and digest resealed.
        0 => {
            apply_byte_edits(&mut optimizer, edits);
            manifest["optimizer"]["len"] = optimizer.len().into();
            manifest["optimizer"]["sha256"] = digest(&optimizer).into();
            manifest.to_string()
        }
        // Typed manifest values.
        1 => {
            apply_json_edits(&mut manifest, edits);
            manifest.to_string()
        }
        // Raw manifest bytes.
        _ => {
            let mut bytes = manifest.to_string().into_bytes();
            apply_byte_edits(&mut bytes, edits);
            String::from_utf8_lossy(&bytes).into_owned()
        }
    };
    if let Ok(trainer) = TrainerCheckpoint::from_parts(text, optimizer, SnapshotLimits::default()) {
        let _ = Fitter::restore(
            fixture.config.clone(),
            fixture.recipe.clone(),
            &fixture.device,
            fixture.inference.clone(),
            trainer,
            SnapshotLimits::default(),
        );
    }
    sweep_autodiff_orphans(&fixture.device);
});

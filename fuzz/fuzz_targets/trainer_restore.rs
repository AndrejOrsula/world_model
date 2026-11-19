//! Trainer snapshot restore: fuzzer edits to a valid trainer checkpoint's optimizer record
//! (length and digest resealed) or manifest, through `TrainerCheckpoint::from_parts` and
//! `Fitter::restore` beside the matching inference checkpoint.
#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use world_model::dynamics::Fitter;
use world_model::snapshot::{SnapshotLimits, TrainerCheckpoint};
use world_model_fuzz::TrainerFixture;

static FIXTURE: OnceLock<TrainerFixture> = OnceLock::new();

fuzz_target!(|data: &[u8]| {
    let fixture = FIXTURE.get_or_init(world_model_fuzz::trainer_fixture);
    let Some((&mode, edits)) = data.split_first() else {
        return;
    };
    let mut manifest = fixture.manifest.clone();
    let mut optimizer = fixture.optimizer.clone();
    let text = match mode % 3 {
        // Burnpack optimizer bytes, with the recorded length and digest resealed.
        0 => {
            world_model_fuzz::apply_byte_edits(&mut optimizer, edits);
            manifest["optimizer"]["len"] = optimizer.len().into();
            manifest["optimizer"]["sha256"] = world_model_fuzz::digest(&optimizer).into();
            manifest.to_string()
        }
        // Typed manifest values.
        1 => {
            world_model_fuzz::apply_json_edits(&mut manifest, edits);
            manifest.to_string()
        }
        // Raw manifest bytes.
        _ => {
            let mut bytes = manifest.to_string().into_bytes();
            world_model_fuzz::apply_byte_edits(&mut bytes, edits);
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
    world_model_fuzz::sweep_autodiff_orphans(&fixture.device);
});

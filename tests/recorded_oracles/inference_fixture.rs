//! Committed inference fixture written by Burn 0.22.0.
//!
//! `tests/fixtures/inference/burn-0.22.0/` holds the manifest and `SafeTensors` weights of a small
//! keyed-initialized model, saved through [`Model::save_checkpoint`] by the build that linked Burn
//! 0.22.0 and committed unchanged. The test loads them through the public ingestion path and
//! compares a fixed keyed-noise inference sequence, bit for bit, with recorded values keyed by
//! floating-point class. It is the cross-version evidence on which a later Burn keeps 0.22.0 in
//! [`ACCEPTED_INFERENCE_PRODUCERS`](world_model::snapshot::ACCEPTED_INFERENCE_PRODUCERS), as the
//! supported-producer policy requires (Burn 0.22.1 admitted it), so neither
//! the files nor their recorded values change when Burn does. [`write_inference_fixture`] wrote
//! the files; the directory's `README.md` gives the command.

use std::num::NonZeroUsize;
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use serde_json::Value;
use sha2::Sha256;
use world_model::config::Field::Set;
use world_model::dynamics::{ConfigInput, Init, Model, Noise, NoiseKey, ResolvedConfig, StreamId};
use world_model::snapshot::{BURN_VERSION, Checkpoint};

use crate::common::FlexRngGuard;

/// The fixture's directory under `tests/fixtures/inference/`, named after the Burn release that
/// wrote it.
macro_rules! fixture_directory {
    () => {
        "burn-0.22.0"
    };
}

const MANIFEST: &str = include_str!(concat!(
    "../fixtures/inference/",
    fixture_directory!(),
    "/manifest.json"
));
const WEIGHTS: &[u8] = include_bytes!(concat!(
    "../fixtures/inference/",
    fixture_directory!(),
    "/weights.safetensors"
));
/// SHA-256 of the committed files: any rewrite of them, including a regeneration, fails here.
const MANIFEST_SHA256: &str = "4e275462250dac85dfe74ba2aa7b4751c98bf7c7b1d42e0a010608b01231d312";
const WEIGHTS_SHA256: &str = "0899658198daf3b113f5e365f101153cbc297ef677cb0ca514a46113eef93136";

const INIT_KEY: u64 = 1013;
const NOISE_KEY: u64 = 1019;
const LANES: usize = 2;
const STEPS: usize = 3;
const HORIZON: usize = 2;
const PARTICLES: usize = 2;
const OBS: usize = 3;
const ACTIONS: usize = 2;

fn fixture_config() -> ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Set(6);
    layer.groups = Set(2);
    layer.classes = Set(3);
    layer.feature = Set(5);
    layer.obs_dim = Set(OBS);
    layer.n_actions = Set(ACTIONS);
    layer.unimix = Set(0.1);
    ConfigInput::resolve_layers(&[layer]).unwrap()
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::Digest as _;

    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn noise() -> Noise {
    Noise::Keyed {
        key: NoiseKey::new(NOISE_KEY),
        stream: StreamId::new(0),
    }
}

/// `len` dyadic inputs in `[-1, 1]`, exact in `f32`, so every floating-point class gets the same
/// input bits.
fn inputs(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index * 5 + offset) % 17) as f32 / 8.0 - 1.0)
        .collect()
}

/// Appends `tensor`'s dims, then its `f32` bits, one line per row of its last axis.
fn push_bits<const D: usize>(out: &mut String, label: &str, tensor: Tensor<D>) {
    use std::fmt::Write as _;

    let dims = tensor.dims();
    let width = dims[D - 1];
    writeln!(out, "{label} dims {dims:?}").unwrap();
    let values = tensor.into_data().try_to_vec::<f32>().unwrap();
    for (row, chunk) in values.chunks_exact(width).enumerate() {
        write!(out, "{label} {row}").unwrap();
        for value in chunk {
            write!(out, " {:08x}", value.to_bits()).unwrap();
        }
        out.push('\n');
    }
}

/// The fixed public inference sequence: `STEPS` keyed-noise observations, reading the
/// reconstruction and the action-conditioned outputs after each, then `HORIZON`-step mean-field
/// and keyed sampled forecasts from the last posterior.
fn report(model: &Model, device: &Device) -> String {
    let mut out = String::new();
    let mut carry = model
        .initial_carry(NonZeroUsize::new(LANES).unwrap())
        .unwrap();
    let mut step = 0;
    let posterior = loop {
        let observations = Tensor::<2>::from_data(
            TensorData::new(inputs(LANES * OBS, step * 7), [LANES, OBS]),
            device,
        );
        let actions = Tensor::<2>::from_data(
            TensorData::new(inputs(LANES * ACTIONS, step * 7 + 3), [LANES, ACTIONS]),
            device,
        );
        let posterior = model.observe(&carry, observations, noise()).unwrap();
        push_bits(
            &mut out,
            &format!("t={step} reconstruction"),
            model.reconstruct(&posterior).unwrap(),
        );
        let outputs = model
            .transition_outputs(&posterior, actions.clone())
            .unwrap();
        push_bits(&mut out, &format!("t={step} reward"), outputs.reward);
        push_bits(
            &mut out,
            &format!("t={step} continuation"),
            outputs.continuation_logit,
        );
        step += 1;
        if step == STEPS {
            break posterior;
        }
        carry = model.advance(&posterior, actions).unwrap();
    };
    let actions = Tensor::<3>::from_data(
        TensorData::new(
            inputs(LANES * HORIZON * ACTIONS, 11),
            [LANES, HORIZON, ACTIONS],
        ),
        device,
    );
    let mean_field = model
        .forecast_mean_field(&posterior, actions.clone())
        .unwrap();
    push_bits(
        &mut out,
        "mean-field observations",
        mean_field.future_observations,
    );
    push_bits(&mut out, "mean-field latents", mean_field.future_latents);
    let sampled = model
        .forecast_sampled(
            &posterior,
            actions,
            NonZeroUsize::new(PARTICLES).unwrap(),
            noise(),
        )
        .unwrap();
    push_bits(
        &mut out,
        "sampled observations",
        sampled.future_observations,
    );
    push_bits(&mut out, "sampled latents", sampled.future_latents);
    out
}

#[test]
fn burn_0_22_0_inference_fixture_loads_with_the_recorded_outputs() {
    assert_eq!(
        sha256(MANIFEST.as_bytes()),
        MANIFEST_SHA256,
        "the committed fixture manifest changed"
    );
    assert_eq!(
        sha256(WEIGHTS),
        WEIGHTS_SHA256,
        "the committed fixture weights changed"
    );
    let manifest: Value = serde_json::from_str(MANIFEST).unwrap();
    assert_eq!(
        format!(
            "burn-{}",
            manifest["producer"]["burn_version"].as_str().unwrap()
        ),
        fixture_directory!(),
        "the fixture directory names its producer"
    );

    let device = Device::flex();
    let checkpoint = Checkpoint::from_parts(MANIFEST.to_owned(), WEIGHTS.to_vec()).unwrap();
    let model = {
        // The load builds its model with compatibility initializers before applying the fixture
        // weights, so it draws from Flex's global RNG; every draw after it is keyed.
        let _rng = FlexRngGuard::lock();
        Model::load_checkpoint(&fixture_config(), &device, checkpoint).unwrap()
    };
    let report = report(&model, &device);
    println!("{report}");
    // The `x86_64-fma` reference matches the report from `write_inference_fixture`.
    // The `aarch64-neon` reference is bit-identical for this fixture.
    crate::golden::assert_report(
        concat!("inference fixture ", fixture_directory!()),
        &report,
        &[
            (
                "x86_64-fma",
                "\
                 t=0 reconstruction dims [2, 3]\n\
                 t=0 reconstruction 0 be4205fb bed365db 3eb461d5\n\
                 t=0 reconstruction 1 be141922 beff5d96 3e8aaef8\n\
                 t=0 reward dims [2, 1]\n\
                 t=0 reward 0 3cb8c76a\n\
                 t=0 reward 1 3d95d5a9\n\
                 t=0 continuation dims [2, 1]\n\
                 t=0 continuation 0 bec99cf0\n\
                 t=0 continuation 1 beb08c3a\n\
                 t=1 reconstruction dims [2, 3]\n\
                 t=1 reconstruction 0 be4e3f09 bedb93ce 3eaf9ec2\n\
                 t=1 reconstruction 1 be11ead4 bec37447 3ebd4218\n\
                 t=1 reward dims [2, 1]\n\
                 t=1 reward 0 3d6ab687\n\
                 t=1 reward 1 3d224a57\n\
                 t=1 continuation dims [2, 1]\n\
                 t=1 continuation 0 beb58e15\n\
                 t=1 continuation 1 bebc992f\n\
                 t=2 reconstruction dims [2, 3]\n\
                 t=2 reconstruction 0 be3cc3bf bed452b8 3eb59dd2\n\
                 t=2 reconstruction 1 be149577 bec3d3d6 3ec20561\n\
                 t=2 reward dims [2, 1]\n\
                 t=2 reward 0 ba51b600\n\
                 t=2 reward 1 3d8a18bd\n\
                 t=2 continuation dims [2, 1]\n\
                 t=2 continuation 0 becd3b22\n\
                 t=2 continuation 1 be810cda\n\
                 mean-field observations dims [2, 2, 3]\n\
                 mean-field observations 0 be16e398 bec52935 3ebe4fd7\n\
                 mean-field observations 1 be1bb99f bec70249 3ebde202\n\
                 mean-field observations 2 be128bb6 bec346fe 3ec06e74\n\
                 mean-field observations 3 be129188 bec3455b 3ec08bd8\n\
                 mean-field latents dims [2, 2, 6]\n\
                 mean-field latents 0 3eae96ce 3eb8a85f 3e98c0d2 3e9535fc 3ea20c20 3ec8bde1\n\
                 mean-field latents 1 3ead8e03 3eb96283 3e990f77 3e94e4d0 3ea2f3e7 3ec82749\n\
                 mean-field latents 2 3eae5252 3eb52124 3e9c8c89 3e979cc1 3e9f6659 3ec8fce5\n\
                 mean-field latents 3 3eae0580 3eb65154 3e9ba92a 3e96c86b 3ea09da4 3ec899ef\n\
                 sampled observations dims [2, 2, 2, 3]\n\
                 sampled observations 0 be4c41c4 bee7a6b4 3ea1bfdd\n\
                 sampled observations 1 be661b7c bee0e219 3eaadf53\n\
                 sampled observations 2 be1339c6 bec31600 3ec3dd5d\n\
                 sampled observations 3 be47077f bee2d4ff 3ea9c8f9\n\
                 sampled observations 4 be11eb69 bec3741d 3ebd4508\n\
                 sampled observations 5 be4b9890 bf0360ec 3e8b9053\n\
                 sampled observations 6 be1b31de bec6336f 3eb9f626\n\
                 sampled observations 7 be154bdd bec20b52 3ebf1562\n\
                 sampled latents dims [2, 2, 2, 6]\n\
                 sampled latents 0 00000000 3f800000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 1 00000000 3f800000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 2 00000000 00000000 3f800000 3f800000 00000000 00000000\n\
                 sampled latents 3 00000000 3f800000 00000000 3f800000 00000000 00000000\n\
                 sampled latents 4 3f800000 00000000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 5 00000000 3f800000 00000000 00000000 00000000 3f800000\n\
                 sampled latents 6 3f800000 00000000 00000000 3f800000 00000000 00000000\n\
                 sampled latents 7 3f800000 00000000 00000000 00000000 3f800000 00000000\n",
            ),
            (
                "aarch64-neon",
                "\
                 t=0 reconstruction dims [2, 3]\n\
                 t=0 reconstruction 0 be4205fb bed365db 3eb461d5\n\
                 t=0 reconstruction 1 be141922 beff5d96 3e8aaef8\n\
                 t=0 reward dims [2, 1]\n\
                 t=0 reward 0 3cb8c76a\n\
                 t=0 reward 1 3d95d5a9\n\
                 t=0 continuation dims [2, 1]\n\
                 t=0 continuation 0 bec99cf0\n\
                 t=0 continuation 1 beb08c3a\n\
                 t=1 reconstruction dims [2, 3]\n\
                 t=1 reconstruction 0 be4e3f09 bedb93ce 3eaf9ec2\n\
                 t=1 reconstruction 1 be11ead4 bec37447 3ebd4218\n\
                 t=1 reward dims [2, 1]\n\
                 t=1 reward 0 3d6ab687\n\
                 t=1 reward 1 3d224a57\n\
                 t=1 continuation dims [2, 1]\n\
                 t=1 continuation 0 beb58e15\n\
                 t=1 continuation 1 bebc992f\n\
                 t=2 reconstruction dims [2, 3]\n\
                 t=2 reconstruction 0 be3cc3bf bed452b8 3eb59dd2\n\
                 t=2 reconstruction 1 be149577 bec3d3d6 3ec20561\n\
                 t=2 reward dims [2, 1]\n\
                 t=2 reward 0 ba51b600\n\
                 t=2 reward 1 3d8a18bd\n\
                 t=2 continuation dims [2, 1]\n\
                 t=2 continuation 0 becd3b22\n\
                 t=2 continuation 1 be810cda\n\
                 mean-field observations dims [2, 2, 3]\n\
                 mean-field observations 0 be16e398 bec52935 3ebe4fd7\n\
                 mean-field observations 1 be1bb99f bec70249 3ebde202\n\
                 mean-field observations 2 be128bb6 bec346fe 3ec06e74\n\
                 mean-field observations 3 be129188 bec3455b 3ec08bd8\n\
                 mean-field latents dims [2, 2, 6]\n\
                 mean-field latents 0 3eae96ce 3eb8a85f 3e98c0d2 3e9535fc 3ea20c20 3ec8bde1\n\
                 mean-field latents 1 3ead8e03 3eb96283 3e990f77 3e94e4d0 3ea2f3e7 3ec82749\n\
                 mean-field latents 2 3eae5252 3eb52124 3e9c8c89 3e979cc1 3e9f6659 3ec8fce5\n\
                 mean-field latents 3 3eae0580 3eb65154 3e9ba92a 3e96c86b 3ea09da4 3ec899ef\n\
                 sampled observations dims [2, 2, 2, 3]\n\
                 sampled observations 0 be4c41c4 bee7a6b4 3ea1bfdd\n\
                 sampled observations 1 be661b7c bee0e219 3eaadf53\n\
                 sampled observations 2 be1339c6 bec31600 3ec3dd5d\n\
                 sampled observations 3 be47077f bee2d4ff 3ea9c8f9\n\
                 sampled observations 4 be11eb69 bec3741d 3ebd4508\n\
                 sampled observations 5 be4b9890 bf0360ec 3e8b9053\n\
                 sampled observations 6 be1b31de bec6336f 3eb9f626\n\
                 sampled observations 7 be154bdd bec20b52 3ebf1562\n\
                 sampled latents dims [2, 2, 2, 6]\n\
                 sampled latents 0 00000000 3f800000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 1 00000000 3f800000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 2 00000000 00000000 3f800000 3f800000 00000000 00000000\n\
                 sampled latents 3 00000000 3f800000 00000000 3f800000 00000000 00000000\n\
                 sampled latents 4 3f800000 00000000 00000000 00000000 3f800000 00000000\n\
                 sampled latents 5 00000000 3f800000 00000000 00000000 00000000 3f800000\n\
                 sampled latents 6 3f800000 00000000 00000000 3f800000 00000000 00000000\n\
                 sampled latents 7 3f800000 00000000 00000000 00000000 3f800000 00000000\n",
            ),
        ],
    );
}

/// Writes the fixture of the Burn this build links into `tests/fixtures/inference/burn-<version>/`
/// when `WORLD_MODEL_WRITE_INFERENCE_FIXTURE=1`, and prints each file's size and SHA-256 and the
/// fresh model's report. Without the variable it writes nothing.
#[test]
#[ignore = "writes the committed inference fixture; see tests/fixtures/inference/burn-0.22.0/README.md"]
fn write_inference_fixture() {
    if std::env::var_os("WORLD_MODEL_WRITE_INFERENCE_FIXTURE").is_none_or(|value| value != "1") {
        println!("WORLD_MODEL_WRITE_INFERENCE_FIXTURE is not 1; nothing written");
        return;
    }
    let device = Device::flex();
    let model = fixture_config()
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(INIT_KEY)))
        .unwrap();
    let checkpoint = model.save_checkpoint().unwrap();
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/inference")
        .join(format!("burn-{BURN_VERSION}"));
    std::fs::create_dir_all(&directory).unwrap();
    for (name, bytes) in [
        ("manifest.json", checkpoint.manifest_json().as_bytes()),
        ("weights.safetensors", checkpoint.weights()),
    ] {
        let path = directory.join(name);
        std::fs::write(&path, bytes).unwrap();
        println!(
            "wrote {} ({} bytes, sha256 {})",
            path.display(),
            bytes.len(),
            sha256(bytes)
        );
    }
    println!("{}", report(&model, &device));
}

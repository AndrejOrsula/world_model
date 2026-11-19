use burn::tensor::Device;

use super::super::noise::{NoiseKey, StreamId};
use super::Model;
use crate::config::Init;
use crate::dynamics::config::ResolvedConfig;
use crate::dynamics::noise::Noise;

/// A model with keyed initialization, which leaves Flex's global RNG alone.
fn keyed_model(config: &ResolvedConfig, device: &Device, key: u64) -> Model {
    config
        .build_model_with_init(device, Init::Keyed(NoiseKey::new(key)))
        .expect("a resolved configuration should build a keyed model")
}

/// Keyed noise for a test that needs no compatibility draws.
fn keyed_noise(key: u64) -> Noise {
    Noise::Keyed {
        key: NoiseKey::new(key),
        stream: StreamId::new(0),
    }
}

mod checkpoint;
mod construction;
mod inference;
mod losses;
mod validation;

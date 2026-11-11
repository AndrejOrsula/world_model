use super::*;
use crate::data::BatchShape;
use crate::dynamics::config::ConfigInput;
use crate::internal::golden::bits;

/// A model with keyed initialization, which leaves Flex's global RNG alone.
fn keyed_model(config: &ResolvedConfig, device: &Device, key: u64) -> Model {
    config
        .build_model_with_init(device, Init::Keyed(super::super::noise::NoiseKey::new(key)))
        .expect("a resolved configuration should build a keyed model")
}

/// Keyed noise for a test that needs no compatibility draws.
fn keyed_noise(key: u64) -> Noise {
    Noise::Keyed {
        key: super::super::noise::NoiseKey::new(key),
        stream: super::super::noise::StreamId::new(0),
    }
}

mod checkpoint;
mod construction;
mod inference;
mod losses;
mod validation;

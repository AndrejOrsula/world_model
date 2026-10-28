use super::*;
use crate::data::BatchShape;
use crate::dynamics::config::ConfigInput;

fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data contains f32 values")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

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

fn tensor_bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data contains f32 values")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

mod checkpoint;
mod construction;
mod inference;
mod losses;
mod validation;

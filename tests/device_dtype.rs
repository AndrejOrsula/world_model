#![cfg(feature = "flex")]
//! Device float-type admission for the model builders.
//!
//! This file is its own test binary on purpose: a device's default dtypes are configured once
//! per process, so the F64 device below must not share a process with tests that build F32
//! models on the Flex device.

use burn::tensor::{Device, FloatDType};
use world_model::dynamics::{ConfigInput as DynamicsConfigInput, Init as DynamicsInit, NoiseKey};
use world_model::error::ConfigError;

#[test]
fn builders_reject_a_device_without_f32_float_defaults() {
    let mut device = Device::flex();
    device
        .configure(FloatDType::F64)
        .expect("Flex accepts F64 float defaults before any tensor exists");
    let expected = ConfigError::Invalid {
        field: "device float dtype",
        reason: "must be f32",
    };

    let dynamics = DynamicsConfigInput::resolve_layers(&[]).unwrap();
    assert_eq!(dynamics.build_model(&device).err(), Some(expected.clone()));
    assert_eq!(
        dynamics
            .build_model_with_init(&device, DynamicsInit::Keyed(NoiseKey::new(3)))
            .err(),
        Some(expected.clone())
    );
}

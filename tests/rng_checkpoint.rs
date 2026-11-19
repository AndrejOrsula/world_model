#![cfg(all(feature = "checkpoint", feature = "flex"))]

mod common;

use burn::tensor::{Device, Distribution, Tensor};
use common::FlexRngGuard;
use world_model::dynamics::{ConfigInput, Init, Model, NoiseKey};

#[test]
fn loading_checkpoint_preserves_process_global_flex_rng() {
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = config
        .build_model_with_init(&device, Init::Keyed(NoiseKey::new(13)))
        .unwrap();
    let checkpoint = model.save_checkpoint().unwrap();

    device.seed(0x91);
    let expected = common::bits(Tensor::<1>::random([8], Distribution::Default, &device));

    // Calibrate the observer: compatibility initialization consumes this stream when
    // its lazy parameters are materialized by checkpoint serialization.
    device.seed(0x91);
    let compatibility_model = config.build_model(&device).unwrap();
    let _compatibility_checkpoint = compatibility_model.save_checkpoint().unwrap();
    let after_compatibility_init =
        common::bits(Tensor::<1>::random([8], Distribution::Default, &device));
    assert_ne!(after_compatibility_init, expected);

    device.seed(0x91);
    let restored = Model::load_checkpoint(&config, &device, checkpoint.clone()).unwrap();
    assert_eq!(
        restored.save_checkpoint().unwrap().weights(),
        checkpoint.weights(),
        "no-draw construction changed restored checkpoint weights"
    );
    let actual = common::bits(Tensor::<1>::random([8], Distribution::Default, &device));

    assert_eq!(
        actual, expected,
        "checkpoint load advanced Flex's global RNG"
    );
}

#![cfg(feature = "flex")]

mod common;

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Tensor};
use common::FlexRngGuard;
use world_model::config::Field;
use world_model::dynamics::{ConfigInput, Init};

struct Values(Vec<Vec<f32>>);

impl ModuleVisitor for Values {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.push(
            param
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("parameter data should convert to f32"),
        );
    }
}

fn values<M: Module>(module: &M) -> Vec<Vec<f32>> {
    let mut values = Values(Vec::new());
    module.visit(&mut values);
    values.0
}

#[test]
fn compat_init_is_bit_identical_to_the_existing_build_model_path() {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();

    // Both builds draw from Flex's global RNG after the same reseed.
    let _rng = FlexRngGuard::lock();
    device.seed(0x91);
    let compat = config.build_model_with_init(&device, Init::Compat).unwrap();
    let compat_values = values(&compat);
    device.seed(0x91);
    let previous = config.build_model(&device).unwrap();
    assert_eq!(compat_values, values(&previous));
}

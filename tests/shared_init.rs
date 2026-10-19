use world_model::{config::Init, dynamics};

fn accepts_shared_init(_: Init) {}

const _: fn(dynamics::Init) = accepts_shared_init;
const _: fn(dynamics::model::Init) = accepts_shared_init;

#[cfg(feature = "flex")]
#[test]
fn one_shared_init_value_builds_a_model() {
    use burn::tensor::Device;

    let init = Init::Keyed(dynamics::NoiseKey::new(17));
    let device = Device::flex();

    let dynamics_config = dynamics::ConfigInput::resolve_layers(&[]).unwrap();
    let _model = dynamics_config
        .build_model_with_init(&device, init)
        .unwrap();
}

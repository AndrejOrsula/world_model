use world_model::config::Init;
use world_model::dynamics;
#[cfg(feature = "flex")]
use world_model::dynamics::NoiseKey;

fn accepts_shared_init(_: Init) {}

// Each public alias path must name the one shared type, so the qualification is the check.
#[allow(
    unused_qualifications,
    reason = "the qualified alias path is the check"
)]
const _: fn(dynamics::Init) = accepts_shared_init;
#[allow(
    unused_qualifications,
    reason = "the qualified alias path is the check"
)]
const _: fn(dynamics::model::Init) = accepts_shared_init;

#[cfg(feature = "flex")]
#[test]
fn one_shared_init_value_builds_a_model() {
    use burn::tensor::Device;

    let init = Init::Keyed(NoiseKey::new(17));
    let device = Device::flex();

    let dynamics_config = dynamics::ConfigInput::resolve_layers(&[]).unwrap();
    let _model = dynamics_config
        .build_model_with_init(&device, init)
        .unwrap();
}

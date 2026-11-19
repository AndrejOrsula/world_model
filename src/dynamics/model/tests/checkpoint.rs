#[cfg(feature = "checkpoint")]
use burn::tensor::{Device, Tensor};

#[cfg(feature = "checkpoint")]
use super::keyed_model;
#[cfg(feature = "checkpoint")]
use crate::dynamics::config::ConfigInput;
#[cfg(feature = "checkpoint")]
use crate::error::SnapshotError;

#[cfg(feature = "checkpoint")]
#[test]
fn checkpoint_save_rejects_nonfinite_model_weights() {
    use burn::module::{Module, ModuleMapper, Param};
    struct Poison;
    impl ModuleMapper for Poison {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            param.map(|tensor| tensor.mul_scalar(f32::NAN))
        }
    }
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let model = keyed_model(&config, &Device::flex(), 0x53).map(&mut Poison);
    assert!(
        matches!(model.save_checkpoint(), Err(SnapshotError::Weights { .. })),
        "checkpoint save accepted non-finite weights"
    );
}

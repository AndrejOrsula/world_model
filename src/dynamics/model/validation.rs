use super::{Carry, Device, Dynamics, Model, ModelError, ModelShape, Posterior, Tensor};

impl Model {
    pub(in crate::dynamics) fn check_input<const D: usize>(
        &self,
        field: &'static str,
        input: &Tensor<D>,
        expected: &[usize],
    ) -> Result<(), ModelError> {
        self.check_input_context(input)?;
        let actual = input.dims();
        let empty_action_width = field.ends_with("actions")
            && expected.last() == Some(&0)
            && actual.as_slice() == expected;
        if actual.contains(&0) && !empty_action_width {
            return Err(ModelError::InvalidInput(
                "tensor dimensions must be nonzero",
            ));
        }
        if actual.as_slice() != expected {
            return Err(ModelError::Shape {
                field,
                expected: expected.to_vec(),
                actual: actual.to_vec(),
            });
        }
        Ok(())
    }
    pub(in crate::dynamics) fn check_input_context<const D: usize>(
        &self,
        input: &Tensor<D>,
    ) -> Result<(), ModelError> {
        if input.dtype() != burn::tensor::DType::F32 {
            return Err(ModelError::InvalidInput(
                "model inputs must use f32 tensors",
            ));
        }
        let device = self.device();
        if input.device() != device || input.is_autodiff() != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    pub(super) fn check_carry(&self, carry: &Carry) -> Result<(), ModelError> {
        if carry.revision != self.revision {
            return Err(ModelError::StaleCarry);
        }
        if carry.semantic_identity != self.shape.config_identity {
            return Err(ModelError::SemanticIdentityMismatch);
        }
        if carry.config_digest != self.shape.config_digest {
            return Err(ModelError::ConfigMismatch {
                expected: self.shape.config_digest,
                actual: carry.config_digest,
            });
        }
        let device = self.device();
        if carry.device != device || carry.autodiff != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    pub(super) fn check_posterior(&self, posterior: &Posterior) -> Result<(), ModelError> {
        if posterior.revision != self.revision {
            return Err(ModelError::StaleCarry);
        }
        if posterior.semantic_identity != self.shape.config_identity {
            return Err(ModelError::SemanticIdentityMismatch);
        }
        if posterior.config_digest != self.shape.config_digest {
            return Err(ModelError::ConfigMismatch {
                expected: self.shape.config_digest,
                actual: posterior.config_digest,
            });
        }
        let device = self.device();
        if posterior.device != device || posterior.autodiff != device.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        Ok(())
    }
    pub(crate) fn inner(&self) -> &Dynamics {
        &self.inner
    }
    /// The device of the model's parameters, read from one encoder weight (see
    /// `LatentEncoder::device`).
    pub(crate) fn device(&self) -> Device {
        self.inner.encoder.device()
    }
    pub(in crate::dynamics) fn shape(&self) -> &ModelShape {
        &self.shape
    }
}

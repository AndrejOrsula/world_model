use burn::tensor::DType;

use super::{Binding, Carry, Device, Dynamics, Model, ModelError, ModelShape, Posterior, Tensor};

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
        if input.dtype() != DType::F32 {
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
    /// The binding new carries and posteriors record for this model on `device`.
    pub(super) fn binding(&self, device: &Device) -> Binding {
        Binding {
            revision: self.revision,
            semantic_identity: self.shape.config_identity.clone(),
            config_digest: self.shape.config_digest,
            device: device.clone(),
            autodiff: device.is_autodiff(),
        }
    }
    pub(super) fn check_carry(&self, carry: &Carry) -> Result<(), ModelError> {
        self.check_binding(&carry.binding)
    }
    pub(super) fn check_posterior(&self, posterior: &Posterior) -> Result<(), ModelError> {
        self.check_binding(&posterior.binding)
    }
    /// Checks the model binding a carry or posterior records: weight revision, semantic
    /// identity, configuration digest, device and autodiff mode, in that order.
    fn check_binding(&self, binding: &Binding) -> Result<(), ModelError> {
        let Binding {
            revision,
            semantic_identity,
            config_digest,
            device,
            autodiff,
        } = binding;
        if *revision != self.revision {
            return Err(ModelError::StaleCarry);
        }
        if *semantic_identity != self.shape.config_identity {
            return Err(ModelError::SemanticIdentityMismatch);
        }
        if *config_digest != self.shape.config_digest {
            return Err(ModelError::ConfigMismatch {
                expected: self.shape.config_digest,
                actual: *config_digest,
            });
        }
        let own = self.device();
        if *device != own || *autodiff != own.is_autodiff() {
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

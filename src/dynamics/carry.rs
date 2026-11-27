//! Recurrent state ([`Carry`], [`Posterior`]) bound to model weights by [`WeightRevision`].

use burn::tensor::{Device, Tensor};

/// Identifies the current weights. A weight update invalidates earlier carries and posteriors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightRevision(pub(crate) u128);

/// Model identity, revision, device and autodiff mode bound to a [`Carry`] or [`Posterior`].
#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub(crate) revision: WeightRevision,
    pub(crate) semantic_identity: String,
    pub(crate) config_digest: u128,
    pub(crate) device: Device,
    pub(crate) autodiff: bool,
}

/// Recurrent state for one batch of sequences.
#[derive(Clone, Debug)]
pub struct Carry {
    pub(crate) h: Tensor<2>,
    pub(crate) binding: Binding,
    pub(crate) step: u64,
}
impl Carry {
    pub(crate) fn new(h: Tensor<2>, binding: Binding, step: u64) -> Self {
        Self { h, binding, step }
    }
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    /// The creating model's weight revision. It must match the current revision.
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
    pub fn is_autodiff(&self) -> bool {
        self.binding.autodiff
    }
}

/// Assimilated stochastic latent state for one batch of sequences.
#[derive(Clone, Debug)]
pub struct Posterior {
    pub(crate) h: Tensor<2>,
    pub(crate) z: Tensor<2>,
    pub(crate) binding: Binding,
    pub(crate) step: u64,
}

impl Posterior {
    pub(crate) fn new(h: Tensor<2>, z: Tensor<2>, binding: Binding, step: u64) -> Self {
        Self {
            h,
            z,
            binding,
            step,
        }
    }
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
}

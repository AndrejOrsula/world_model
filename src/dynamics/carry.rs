//! Recurrent state ([`Carry`], [`Posterior`]) bound to model weights by [`WeightRevision`].

use burn::tensor::{Device, Tensor};

/// Opaque identity for a model weight state. Creation and each update assign a fresh revision,
/// invalidating carries and posteriors from earlier weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightRevision(pub(crate) u128);

/// The model binding a [`Carry`] or [`Posterior`] records: weight revision, semantic
/// identity, configuration digest, device and autodiff mode.
#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub(crate) revision: WeightRevision,
    pub(crate) semantic_identity: String,
    pub(crate) config_digest: u128,
    pub(crate) device: Device,
    pub(crate) autodiff: bool,
}

/// Recurrent state bound to a model revision, semantic identity, configuration, device and
/// autodiff mode. Model operations reject mismatched state.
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
    /// Number of sequences in the recurrent tensor's leading axis.
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    /// The creating model's weight revision. It must match the current revision.
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
    /// Whether created on an autodiff device. Accepted only by a model with the same mode.
    pub fn is_autodiff(&self) -> bool {
        self.binding.autodiff
    }
}

/// Assimilated latent state with the same revision, configuration and backend binding as
/// [`Carry`]. Model operations reject mismatched state.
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
    /// Number of sequences in the latent tensors' leading axis.
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    /// The producing model's weight revision. It must match the current revision.
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
}

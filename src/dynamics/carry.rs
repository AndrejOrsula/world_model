//! Recurrent state handles ([`Carry`], [`Posterior`]) and the [`WeightRevision`] that binds
//! them to the model weights that produced them.

use burn::tensor::{Device, Tensor};

/// Opaque identity for one model weight state.
///
/// Model creation assigns a revision, and marking it updated assigns a fresh
/// one. Carries and posteriors are accepted only by a model with the same
/// revision, so a weight update invalidates recurrent state created before it.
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

/// Recurrent state bound to one model revision, configuration, and backend.
///
/// The binding includes the model's semantic identity and configuration digest,
/// device, and autodiff mode. Model operations reject state when any binding
/// differs, including after a weight revision changes.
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
    /// Number of independent sequences in this state, the leading axis of its recurrent tensor.
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    /// Weight revision of the model that created this carry; it must equal the model's current
    /// revision for the carry to be accepted.
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
    /// Whether the carry was created on an autodiff device; a model accepts it only when the
    /// model's own device has the same mode.
    pub fn is_autodiff(&self) -> bool {
        self.binding.autodiff
    }
}

/// Assimilated latent state bound to the model that produced it.
///
/// It carries the same revision, configuration, and backend binding as
/// [`Carry`], and model operations reject it if that binding no longer matches.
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
    /// Number of independent sequences in this state, the leading axis of its latent tensors.
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    /// Weight revision of the model that produced this posterior; it must equal the model's
    /// current revision for the posterior to be accepted.
    pub fn revision(&self) -> WeightRevision {
        self.binding.revision
    }
}

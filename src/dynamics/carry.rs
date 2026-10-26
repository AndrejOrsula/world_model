use burn::tensor::{Device, Tensor};

/// Opaque identity for one model weight state.
///
/// Model creation assigns a revision, and marking it updated assigns a fresh
/// one. Carries and posteriors are accepted only by a model with the same
/// revision, so a weight update invalidates recurrent state created before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightRevision(pub(crate) u128);

/// Recurrent state bound to one model revision, configuration, and backend.
///
/// The binding includes the model's semantic identity and configuration digest,
/// device, and autodiff mode. Model operations reject state when any binding
/// differs, including after a weight revision changes.
#[derive(Clone, Debug)]
pub struct Carry {
    pub(crate) h: Tensor<2>,
    pub(crate) revision: WeightRevision,
    pub(crate) semantic_identity: String,
    pub(crate) config_digest: u128,
    pub(crate) device: Device,
    pub(crate) autodiff: bool,
    pub(crate) step: u64,
}
impl Carry {
    pub(crate) fn new(
        h: Tensor<2>,
        revision: WeightRevision,
        semantic_identity: String,
        config_digest: u128,
        device: Device,
        autodiff: bool,
        step: u64,
    ) -> Self {
        Self {
            h,
            revision,
            semantic_identity,
            config_digest,
            device,
            autodiff,
            step,
        }
    }
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    pub fn revision(&self) -> WeightRevision {
        self.revision
    }
    pub fn is_autodiff(&self) -> bool {
        self.autodiff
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
    pub(crate) revision: WeightRevision,
    pub(crate) semantic_identity: String,
    pub(crate) config_digest: u128,
    pub(crate) device: Device,
    pub(crate) autodiff: bool,
    pub(crate) step: u64,
}

impl Posterior {
    /// Keeps state, model identity, revision, and backend binding explicit at
    /// this private construction boundary; grouping these would add no reusable API.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        h: Tensor<2>,
        z: Tensor<2>,
        revision: WeightRevision,
        semantic_identity: String,
        config_digest: u128,
        device: Device,
        autodiff: bool,
        step: u64,
    ) -> Self {
        Self {
            h,
            z,
            revision,
            semantic_identity,
            config_digest,
            device,
            autodiff,
            step,
        }
    }
    pub fn batch_size(&self) -> usize {
        self.h.dims()[0]
    }
    pub fn revision(&self) -> WeightRevision {
        self.revision
    }
}

//! Dynamics model [`Model`] construction, checkpoints, inference and loss evaluation.

use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};

use super::carry::{Binding, Carry, Posterior, WeightRevision};
use super::forecast;
use crate::data::{ValidatedBatch, ValidatedTransitionBatch};
use crate::dynamics::config::ResolvedConfig;
use crate::dynamics::core::{Dynamics, DynamicsConfig, StepInputs};
use crate::dynamics::forecast::ForecastLimits;
use crate::dynamics::losses::{DynamicsLosses, Objective};
use crate::dynamics::noise::Noise;
use crate::error::ModelError;

static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);
static REVISION_PREFIX: OnceLock<u64> = OnceLock::new();

fn next_revision() -> WeightRevision {
    use rand::RngExt;

    let prefix = *REVISION_PREFIX.get_or_init(|| rand::rng().random::<u64>());
    let revision =
        checked_next_counter(&NEXT_REVISION).expect("model weight revision counter exhausted");
    WeightRevision((u128::from(prefix) << 64) | u128::from(revision))
}

fn checked_next_counter(counter: &AtomicU64) -> Option<u64> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1)?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(current),
            Err(observed) => current = observed,
        }
    }
}

/// Dynamics model with private parameters and revision-bound recurrent state.
///
/// # Input validation
///
/// The model checks raw tensor shape, dtype, device and autodiff mode. Carries and posteriors are
/// checked by revision, semantic identity, config digest, then device and autodiff mode.
/// Check finiteness, ranges and schema conformance before upload.
/// Use [`ValidatedBatch`] for training data.
#[derive(Module, Debug)]
pub struct Model {
    inner: Dynamics,
    #[module(skip)]
    revision: WeightRevision,
    #[module(skip)]
    shape: ModelShape,
}

/// Action-conditioned predictions from one posterior. Reward has shape `[B, reward_head_width]`
/// and the continuation logit has shape `[B, 1]`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct TransitionOutputs {
    /// Raw reward has shape `[B, 1]` for scalar heads or `[B, reward_bins]` for symlog two-hot
    /// logits.
    pub reward: Tensor<2>,
    /// Logit whose sigmoid gives the probability the episode continues after this transition.
    pub continuation_logit: Tensor<2>,
}

pub use crate::config::Init;

/// Uploaded transitions for loss evaluation or fitting. At least one row must be valid. Invalid
/// rows are zeroed. Masks and reset boundaries are device tensors. Widths, action-schema identity
/// and device must match the model.
#[derive(Clone, Debug)]
#[must_use]
pub struct PreparedTransitions {
    observations: Tensor<3>,
    actions: Tensor<3>,
    mask: Tensor<2>,
    reset: Tensor<2>,
    valid_rows: usize,
    /// Batch schema's [`crate::data::ActionSchema::semantic_identity_material`].
    action_schema: String,
}

impl PreparedTransitions {
    pub fn batch_size(&self) -> usize {
        self.mask.dims()[0]
    }
    pub fn steps(&self) -> usize {
        self.mask.dims()[1]
    }
    pub fn valid_rows(&self) -> usize {
        self.valid_rows
    }
}

#[derive(Debug, Clone)]
pub(super) struct ModelShape {
    pub(super) hidden: usize,
    pub(super) obs: usize,
    pub(super) actions: usize,
    pub(super) groups: usize,
    pub(super) classes: usize,
    pub(super) unimix: f32,
    pub(super) config_identity: String,
    pub(super) config_digest: u128,
    pub(super) resolved: ResolvedConfig,
}

mod construct;
mod inference;
mod losses;
mod validation;

#[cfg(all(test, feature = "flex"))]
mod tests;

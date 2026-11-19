//! The opaque dynamics model [`Model`]: construction, checkpoints, observation, forecasting and
//! loss evaluation.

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

/// Opaque predictive dynamics model. Parameters stay hidden behind the library boundary.
///
/// # Input validation
///
/// Methods that take tensors directly (`observe*`, [`Model::encode`], [`Model::advance`],
/// `forecast_*`, [`Model::transition_outputs`]) check metadata only: shape, dtype, device,
/// autodiff mode and the carry or posterior identity. They never scan values, so the caller owns
/// finiteness, value ranges and the observation, feature and action schema before upload.
/// [`ValidatedBatch`] is the checked path for training data.
#[derive(Module, Debug)]
pub struct Model {
    inner: Dynamics,
    #[module(skip)]
    revision: WeightRevision,
    #[module(skip)]
    shape: ModelShape,
}

/// Action-conditioned outputs from one posterior state. Both tensors retain their
/// batch axis: reward is `[B, reward_head_width]`, continuation logit is `[B, 1]`.
#[must_use]
#[non_exhaustive]
#[derive(Debug)]
pub struct TransitionOutputs {
    /// Raw reward prediction `[B, 1]` for the scalar head, or `[B, reward_bins]` logits over the
    /// symlog two-hot grid for the categorical head.
    pub reward: Tensor<2>,
    /// Logit whose sigmoid is the probability that the episode continues after this transition.
    pub continuation_logit: Tensor<2>,
}

pub use crate::config::Init;

/// A validated transition batch uploaded once to a model's device, for repeated loss evaluation or
/// fitting (for example the same minibatch in every epoch) without re-uploading it. Invalid rows
/// are zeroed and the valid-row mask and reset boundaries are device tensors, exactly as
/// [`Model::losses_transitions`] prepares them on every call. Any model with the same
/// observation and action widths and the same action-schema identity, on the same device,
/// accepts it.
#[derive(Clone, Debug)]
#[must_use]
pub struct PreparedTransitions {
    observations: Tensor<3>,
    actions: Tensor<3>,
    mask: Tensor<2>,
    reset: Tensor<2>,
    valid_rows: usize,
    /// [`crate::data::ActionSchema::semantic_identity_material`] of the batch's schema.
    action_schema: String,
}

impl PreparedTransitions {
    /// Lane count `B`.
    pub fn batch_size(&self) -> usize {
        self.mask.dims()[0]
    }
    /// Step count `T`.
    pub fn steps(&self) -> usize {
        self.mask.dims()[1]
    }
    /// Number of valid rows; at least one.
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

//! The full dynamics model sequence objective, implemented over [`super::core`].
//!
//! [`run_sequence`] is Oniro's five-term training loss over aligned `T`-row windows: the shared
//! teacher-forced pass with reward and continuation heads added per step, then a free-running
//! overshoot pass. [`run_sequence`] remains available through [`crate::unstable`] as an adapter
//! for callers that provide raw tensors. The stable
//! [`super::model::Model::sequence_objective_losses`] method uses this implementation;
//! [`model_horizon_error`] remains an unstable open-loop diagnostic. The recorded oracle below
//! pins the implementation's random draw order, losses and gradients.

use std::task::{Context, Poll, Waker};

use burn::backend::ExecutionError;
use burn::tensor::{Device, Tensor, TensorData, activation};

use super::core::{self, Dynamics, DynamicsConfig, StepInputs};
use crate::distributions;
use crate::error::ModelError;
use crate::twohot::{Twohot, TwohotError};

/// Upweight the rare terminal ("fall") class in the continuation BCE.
const CONTINUE_POS_WEIGHT: f64 = 15.0;

/// The `[batch, steps, ·]` batch [`run_sequence`] trains on, all on one device.
/// Each batch row must describe a single episode. The mask weights losses only; it does not reset
/// recurrent state or skip computation. If `continues` is zero before the final step, every later
/// step in that row must have a zero mask. A continuation target of zero marks the transition at
/// that row as terminal.
#[derive(Clone, Copy, Debug)]
pub struct SequenceInputs<'a> {
    /// `[batch, steps, obs_dim]` observations.
    pub observations: &'a Tensor<3>,
    /// `[batch, steps, n_actions]` actions in the family's encoding (one-hot for discrete), each
    /// the action taken from that row's state.
    pub actions: &'a Tensor<3>,
    /// `[batch, steps, 1]` raw rewards of each row's transition.
    pub rewards: &'a Tensor<3>,
    /// `[batch, steps, 1]` continuation targets: `0` where the episode ends at that row, `1`
    /// where it continues.
    pub continues: &'a Tensor<3>,
    /// `[batch, steps]` binary loss weights. Zero-weight rows still advance recurrent state.
    pub mask: &'a Tensor<2>,
}

/// Per-step prediction losses, accumulated over a (masked) sequence; each is a one-element tensor
/// still attached to the model's graph.
#[derive(Debug)]
pub struct SeqLosses {
    /// Feature-mean squared reconstruction error, divided by the mask's sum (at least 1).
    pub recon: Tensor<1>,
    /// Reward loss over `[h_t, z_t, a_t]`: squared error for the scalar head, symlog two-hot
    /// cross-entropy for the categorical head; normalised like `recon`.
    pub reward: Tensor<1>,
    /// Balanced posterior-prior KL with the summed free-bits floor; normalised like `recon`.
    pub kl: Tensor<1>,
    /// Free-running (latent-overshooting) reconstruction: warmup on the
    /// posterior, then roll the PRIOR and reconstruct against truth — trains the
    /// prior+decoder for the multi-step open-loop prediction the eval measures.
    pub open_loop: Tensor<1>,
    /// Continuation BCE (predict survival vs the fall) — the control signal.
    pub continue_loss: Tensor<1>,
}

/// Run the dynamics model over one batch of single-episode sequences and accumulate the masked,
/// valid-step-normalised losses. Two passes share the model params:
/// 1. **teacher-forced** (posterior every step): recon + reward + KL — learns the
///    representation and the 1-step dynamics.
/// 2. **free-running overshoot**: `overshoot_warmup` posterior steps, then roll
///    the PRIOR (soft latent) and reconstruct against truth — learns multi-step
///    open-loop prediction, closing the teacher-forcing/free-running gap.
///
/// Both passes follow the module's `h_0 = 0` start-state convention (see the module docs): the
/// first posterior is read at `h = 0` and the GRU advance that produces `h_{t+1}` sits at the END
/// of each loop body. Both encode each step's observation inside the loop, so the encoder
/// gradients accumulate step by step, bit for bit as in Oniro's sequence loss.
///
/// `uniform` supplies the posterior samples' uniform draws in `[0, 1)`: one call per batch row
/// and latent group at each teacher-forced step, masked rows included, in the row order of
/// [`straight_through_unimix`](crate::unstable::straight_through_unimix); the overshoot pass
/// draws nothing. A caller holding a `rand` generator passes `|| rng.random::<f32>()`, so this
/// API does not depend on the caller's `rand` version. The mask weights the losses only: every
/// row is computed, sampled and advanced. A zero continuation target marks the transition at that
/// step as terminal. If it occurs before the final step, all later rows in that batch row must have
/// zero mask; a terminal at the final step is valid. Zero-weight rows after a terminal are
/// permitted, but still advance recurrent state.
///
/// # Errors
///
/// Returns [`ModelError::Shape`] when a tensor disagrees with `config` or with the
/// observations' batch and step counts, checked from metadata before any draw;
/// [`ModelError::InvalidInput`] when a row crosses an episode boundary before a later nonzero
/// mask row, checked before any draw;
/// [`ModelError::InvalidInput`] when the categorical reward head meets a non-finite reward target
/// in any row, masked rows included, checked before any draw; [`ModelError::Limit`] when its
/// two-hot targets would not fit `usize`; and [`ModelError::TensorReadback`] when a host readback
/// fails.
pub fn run_sequence(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: SequenceInputs<'_>,
    overshoot_warmup: usize,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
    run_sequence_inner(
        model,
        config,
        inputs,
        None,
        overshoot_warmup,
        uniform,
        device,
    )
}

/// [`run_sequence`] for backends without synchronous readback, such as browser WebGPU: the same
/// body, device operations and draw order, with its host reads (the episode-window check, the
/// categorical head's reward targets and the two mask-sum normalisers) awaited. On a backend with
/// synchronous readback it returns [`run_sequence`]'s losses bit for bit.
///
/// # Errors
///
/// As [`run_sequence`].
pub async fn run_sequence_async(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: SequenceInputs<'_>,
    overshoot_warmup: usize,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
    run_sequence_body::<AsyncRead>(
        model,
        config,
        inputs,
        None,
        overshoot_warmup,
        uniform,
        device,
    )
    .await
}

/// [`run_sequence`], optionally over precomputed `[batch, steps, feature]` encoder `features`.
/// [`SyncRead`]'s futures are ready when created, so the body completes on its first poll; the
/// `None` arm keeps that invariant a typed [`ModelError::TensorReadback`] rather than a panic.
fn run_sequence_inner(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: SequenceInputs<'_>,
    features: Option<&Tensor<3>>,
    overshoot_warmup: usize,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
    poll_ready(run_sequence_body::<SyncRead>(
        model,
        config,
        inputs,
        features,
        overshoot_warmup,
        uniform,
        device,
    ))
    .unwrap_or(Err(ModelError::TensorReadback(
        "synchronous sequence readback",
    )))
}

/// The one sequence body behind [`run_sequence`] and [`run_sequence_async`]; `R` decides how its
/// host reads complete.
async fn run_sequence_body<R: Readback>(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: SequenceInputs<'_>,
    features: Option<&Tensor<3>>,
    overshoot_warmup: usize,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
    let SequenceInputs {
        observations,
        actions,
        rewards,
        continues,
        mask,
    } = inputs;
    core::check_sequence_shapes(
        config,
        observations,
        actions,
        Some((rewards, continues, mask)),
        features,
    )?;
    validate_single_episode_window::<R>(continues, mask).await?;
    let latent = core::latent_width(config)?;
    let reward_two_hot = reward_targets::<R>(config, rewards, device).await?;

    // --- pass 1: teacher-forced (posterior), with the reward and continuation heads ---
    // Without precomputed features each step encodes inside the loop, as in Oniro's sequence loss,
    // so the encoder gradients accumulate in the same order.
    let mut reward = Tensor::<1>::zeros([1], device);
    let mut continue_loss = Tensor::<1>::zeros([1], device);
    let (recon, kl) = core::teacher_forced(
        model,
        config,
        StepInputs {
            observations,
            actions,
            mask,
            features,
        },
        latent,
        uniform,
        device,
        |step| {
            let (reward_hat, continue_logit) = model.reward_continue(step.state, step.action);
            let reward_loss =
                reward_lane_loss(reward_hat, rewards, reward_two_hot.as_ref(), step.t);
            let continue_t = core::slice_step(continues, step.t, 1);
            reward = reward.clone() + (reward_loss * step.mask.clone()).sum();
            continue_loss = continue_loss.clone()
                + (distributions::continue_bce(continue_logit, continue_t, CONTINUE_POS_WEIGHT)
                    * step.mask)
                    .sum();
            Ok(())
        },
    )?;

    let valid = mask_sum::<R>(mask.clone()).await?;
    let recon = recon.mul_scalar(1.0 / valid);
    let reward = reward.mul_scalar(1.0 / valid);
    let kl = kl.mul_scalar(1.0 / valid);
    let continue_loss = continue_loss.mul_scalar(1.0 / valid);

    let open_loop = overshoot_loss(
        model,
        config,
        StepInputs {
            observations,
            actions,
            mask,
            features,
        },
        overshoot_warmup,
        device,
    );
    let open_loop = open_loop.mul_scalar(1.0 / predicted_valid::<R>(mask, overshoot_warmup).await?);

    Ok(SeqLosses {
        recon,
        reward,
        kl,
        open_loop,
        continue_loss,
    })
}

/// The categorical head's targets, read back and encoded once before the first draw; `None` for
/// the scalar head.
async fn reward_targets<R: Readback>(
    config: &DynamicsConfig,
    rewards: &Tensor<3>,
    device: &Device,
) -> Result<Option<Tensor<3>>, ModelError> {
    let codec = config
        .reward_twohot()
        .map_err(|_| ModelError::InvalidInput("reward two-hot grid is not representable"))?;
    match codec {
        Some(codec) => Ok(Some(two_hot_targets::<R>(rewards, &codec, device).await?)),
        None => Ok(None),
    }
}

/// The overshoot normaliser: the number of valid PREDICTED steps after `overshoot_warmup`.
async fn predicted_valid<R: Readback>(
    mask: &Tensor<2>,
    overshoot_warmup: usize,
) -> Result<f32, ModelError> {
    let [batch, seq_len] = mask.dims();
    if overshoot_warmup < seq_len {
        mask_sum::<R>(mask.clone().slice([0..batch, overshoot_warmup..seq_len])).await
    } else {
        Ok(1.0)
    }
}

/// Step `t`'s per-lane reward loss: MSE for the scalar head, or cross-entropy against the
/// encoded two-hot targets for the categorical head.
fn reward_lane_loss(
    reward_hat: Tensor<2>,
    rewards: &Tensor<3>,
    reward_two_hot: Option<&Tensor<3>>,
    t: usize,
) -> Tensor<1> {
    match reward_two_hot {
        None => core::per_lane_mse(reward_hat, core::slice_step(rewards, t, 1)),
        Some(two_hot) => {
            let bins = two_hot.dims()[2];
            two_hot_cross_entropy(reward_hat, core::slice_step(two_hot, t, bins))
        }
    }
}

/// Pass 2: free-running overshoot (prior rollout) of [`run_sequence`]: the masked open-loop
/// reconstruction sum after `overshoot_warmup`, before normalisation.
fn overshoot_loss(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: StepInputs<'_>,
    overshoot_warmup: usize,
    device: &Device,
) -> Tensor<1> {
    let StepInputs {
        observations,
        actions,
        mask,
        features,
    } = inputs;
    let [batch, seq_len, _] = observations.dims();
    // Same `h_0 = 0` start state and same end-of-body GRU advance as pass 1. Without precomputed
    // features the warmup steps encode one step at a time, which keeps the recorded gradients.
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    let mut open_loop = Tensor::<1>::zeros([1], device);

    for t in 0..seq_len {
        let z = if t < overshoot_warmup {
            let feature = features.map_or_else(
                || {
                    model
                        .encoder
                        .forward(core::slice_step(observations, t, config.obs_dim))
                },
                |features| core::slice_step(features, t, features.dims()[2]),
            );
            let post_logits = model
                .posterior
                .forward(Tensor::cat(vec![h.clone(), feature], 1))
                .reshape([batch, config.groups, config.classes]);
            distributions::soft_latent_unimix(post_logits, config.unimix)
        } else {
            let prior_logits =
                model
                    .prior
                    .forward(h.clone())
                    .reshape([batch, config.groups, config.classes]);
            let z = distributions::soft_latent_unimix(prior_logits, config.unimix);
            let obs_hat = model
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1));
            let obs_t = core::slice_step(observations, t, config.obs_dim);
            let mask_t = core::mask_col(mask, t);
            open_loop = open_loop + (core::per_lane_mse(obs_hat, obs_t) * mask_t).sum();
            z
        };

        if t + 1 < seq_len {
            let gru_in = Tensor::cat(vec![z, core::slice_step(actions, t, config.n_actions)], 1);
            h = model.gru.step(gru_in, h);
        }
    }

    open_loop
}

/// Reject a window that computes a loss after a terminal transition. The legacy mask weights
/// losses but does not stop the recurrent update, so those later states would include a terminal
/// episode's state.
async fn validate_single_episode_window<R: Readback>(
    continues: &Tensor<3>,
    mask: &Tensor<2>,
) -> Result<(), ModelError> {
    let [batch, steps, _] = continues.dims();
    let continues = R::read(continues.clone(), "continuation targets").await?;
    let mask = R::read(mask.clone(), "sequence mask").await?;

    for row in 0..batch {
        let offset = row * steps;
        let mut ended = false;
        for step in 0..steps {
            if ended && mask[offset + step] != 0.0 {
                return Err(ModelError::InvalidInput(
                    "legacy sequence window crosses an episode boundary",
                ));
            }
            if step + 1 < steps && continues[offset + step] == 0.0 {
                ended = true;
            }
        }
    }
    Ok(())
}

/// Open-loop dynamics evaluation. `warmup` posterior steps (observing), then for
/// each horizon `1..=horizon` two predictions, BOTH decoded through the same
/// model so they pay the same autoencoding floor:
/// - **rolled**: roll the PRIOR forward (dynamics ON), decode, score vs truth.
/// - **frozen**: hold the last warmup latent+state fixed (dynamics OFF) — the
///   model's own "predict-no-change" ablation.
///
/// `rolled < frozen` isolates exactly "did the learned dynamics help", free of
/// the autoencoding floor that a raw-obs baseline (velocity/persistence) dodges.
/// Returns `(rolled, frozen)` mean-MSE curves.
///
/// # Errors
///
/// Returns [`ModelError::InvalidInput`] for `warmup == 0`: the frozen ablation is the decode of
/// the LAST OBSERVED step, captured only inside the `t < warmup` branch, so with no warmup step
/// there is nothing to hold (`[world_model] warmup` is schema-declared `0..=100`). Returns
/// [`ModelError::Shape`] when `observations` or `actions` disagree with `config` or with each
/// other, or `warmup + horizon` exceeds the sequence length, and
/// [`ModelError::TensorReadback`] when a curve value cannot be read back.
///
/// Uses the crate's `h_0 = 0` start-state convention (see `dynamics::core`), i.e. the SAME
/// recursion [`run_sequence`] trains: the diagnostic must measure the model at the states the loss
/// actually fit, not one GRU application away from them.
///
/// # Panics
///
/// Panics if no frozen prediction was captured during warmup, which cannot happen once the
/// `warmup == 0` check passes. Burn's tensor operations may panic when `model`'s layer widths
/// differ from `config` or the tensors are not on `device`, which this function does not check.
pub fn model_horizon_error(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    warmup: usize,
    horizon: usize,
    device: &Device,
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    if warmup == 0 {
        return Err(ModelError::InvalidInput(
            "model horizon warmup must be nonzero",
        ));
    }
    let [batch, seq_len] = core::check_sequence_shapes(config, observations, actions, None, None)?;
    let dims = observations.dims();
    let steps = warmup
        .checked_add(horizon)
        .filter(|steps| *steps <= seq_len)
        .ok_or_else(|| ModelError::Shape {
            field: "observations",
            expected: vec![batch, warmup.saturating_add(horizon), dims[2]],
            actual: dims.to_vec(),
        })?;

    let features = core::encode_steps(
        model,
        observations
            .clone()
            .slice([0..batch, 0..warmup, 0..config.obs_dim]),
    );
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);

    let mut rolled = vec![0.0f32; horizon];
    let mut frozen = vec![0.0f32; horizon];
    // The model's reconstruction of the last observed state, held constant.
    let mut frozen_pred: Option<Tensor<2>> = None;

    for t in 0..steps {
        let z = if t < warmup {
            // observe: posterior latent (soft/expected)
            let feature = core::slice_step(&features, t, config.feature);
            let post_logits = model
                .posterior
                .forward(Tensor::cat(vec![h.clone(), feature], 1))
                .reshape([batch, config.groups, config.classes]);
            let z = distributions::soft_latent_unimix(post_logits, config.unimix);
            if t == warmup - 1 {
                frozen_pred = Some(
                    model
                        .decoder
                        .forward(Tensor::cat(vec![h.clone(), z.clone()], 1)),
                );
            }
            z
        } else {
            // predict: roll the prior, decode, score against the true (unseen) obs
            let prior_logits =
                model
                    .prior
                    .forward(h.clone())
                    .reshape([batch, config.groups, config.classes]);
            let z = distributions::soft_latent_unimix(prior_logits, config.unimix);
            let obs_hat = model
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1));
            let obs_t = core::slice_step(observations, t, config.obs_dim);
            rolled[t - warmup] = scalar(mse(obs_hat, obs_t.clone()), "model horizon error")?;
            // `warmup >= 1` is checked above, so step `warmup - 1` captured the prediction.
            let frozen_hat = frozen_pred
                .clone()
                .expect("frozen prediction captured during warmup");
            frozen[t - warmup] = scalar(mse(frozen_hat, obs_t), "model horizon error")?;
            z
        };

        if t + 1 < steps {
            // The diagnostic keeps the replay/action index unchanged: `a_t` is the action leaving
            // the state whose posterior/prior was read at step `t`, and advances the recursion to
            // `h_{t+1}`. Reward/continuation diagnostics, if added, must read this same `a_t`.
            let action_t = core::slice_step(actions, t, config.n_actions);
            let gru_in = Tensor::cat(vec![z, action_t], 1);
            h = model.gru.step(gru_in, h);
        }
    }
    Ok((rolled, frozen))
}

/// Read the `[batch, steps, 1]` raw reward targets back once and encode every row, masked rows
/// included, as its symlog two-hot vector: `[batch, steps, bins]` on `device`, which
/// the loss slices per step. Rows are encoded step by step, batch rows within a step, so
/// the first invalid target reported is the earliest step's. Only taken with the categorical head
/// (`reward_bins >= 2`).
async fn two_hot_targets<R: Readback>(
    rewards: &Tensor<3>,
    codec: &Twohot,
    device: &Device,
) -> Result<Tensor<3>, ModelError> {
    let [batch, steps, _] = rewards.dims();
    let bins = codec.bins();
    let targets = R::read(rewards.clone(), "reward target").await?;
    let len = targets.len().checked_mul(bins).ok_or(ModelError::Limit {
        what: "legacy two-hot reward targets",
    })?;
    let mut two_hot = vec![0.0f32; len];
    for t in 0..steps {
        for b in 0..batch {
            let row = b * steps + t;
            codec
                .encode_into(targets[row], &mut two_hot[row * bins..(row + 1) * bins])
                .map_err(|error| match error {
                    TwohotError::NonFiniteTarget => {
                        ModelError::InvalidInput("legacy reward target must be finite")
                    }
                    _ => ModelError::InvalidInput("legacy reward target does not fit the codec"),
                })?;
        }
    }
    Ok(Tensor::from_data(
        TensorData::new(two_hot, [batch, steps, bins]),
        device,
    ))
}

/// Per-lane two-hot cross-entropy `-(two_hot · log_softmax(logits))`: `[batch]` from
/// `[batch, bins]` reward logits and their encoded targets.
fn two_hot_cross_entropy(prediction: Tensor<2>, two_hot: Tensor<2>) -> Tensor<1> {
    let [batch, _] = prediction.dims();
    (activation::log_softmax(prediction, 1) * two_hot)
        .sum_dim(1)
        .neg()
        .reshape([batch])
}

async fn mask_sum<R: Readback>(mask: Tensor<2>) -> Result<f32, ModelError> {
    let what = "sequence mask sum";
    let sum = R::read(mask.sum(), what).await?;
    Ok(sum
        .first()
        .copied()
        .ok_or(ModelError::TensorReadback(what))?
        .max(1.0))
}

/// How the sequence body completes a host read: blocking ([`SyncRead`]) or awaited
/// ([`AsyncRead`]). Either way the bytes are the same.
trait Readback {
    fn read<const D: usize>(
        tensor: Tensor<D>,
        what: &'static str,
    ) -> impl Future<Output = Result<Vec<f32>, ModelError>>;
}

/// Synchronous readback; its future is ready when created.
enum SyncRead {}

impl Readback for SyncRead {
    fn read<const D: usize>(
        tensor: Tensor<D>,
        what: &'static str,
    ) -> impl Future<Output = Result<Vec<f32>, ModelError>> {
        std::future::ready(host_values(tensor.try_into_data(), what))
    }
}

/// Awaited readback, for backends that cannot read synchronously.
enum AsyncRead {}

impl Readback for AsyncRead {
    async fn read<const D: usize>(
        tensor: Tensor<D>,
        what: &'static str,
    ) -> Result<Vec<f32>, ModelError> {
        host_values(tensor.into_data_async().await, what)
    }
}

fn host_values(
    data: Result<TensorData, ExecutionError>,
    what: &'static str,
) -> Result<Vec<f32>, ModelError> {
    data.ok()
        .and_then(|data| data.try_to_vec::<f32>().ok())
        .ok_or(ModelError::TensorReadback(what))
}

/// Poll `future` once: `Some` when it completed, `None` when it would wait.
fn poll_ready<F: Future>(future: F) -> Option<F::Output> {
    let mut context = Context::from_waker(Waker::noop());
    match std::pin::pin!(future).poll(&mut context) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}

/// Read a one-element tensor back to the host.
fn scalar(tensor: Tensor<1>, what: &'static str) -> Result<f32, ModelError> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .ok()
        .and_then(|values| values.first().copied())
        .ok_or(ModelError::TensorReadback(what))
}

/// Mean-squared error over all elements (used for the scalar eval metrics).
fn mse<const D: usize>(prediction: Tensor<D>, target: Tensor<D>) -> Tensor<1> {
    (prediction - target).powf_scalar(2.0).mean()
}

/// Fixed-input regression oracle for the legacy sequence losses. Each case feeds seeded `StdRng`
/// draws through the injected uniform closure and pins the exact draws consumed, the loss bits and,
/// with `training`, a digest of every parameter and input gradient. The expected reports were
/// recorded from the host-sampling, two-pass implementation before the device-sampling and
/// trimmed-core changes; a changed report is a behaviour change, never a tolerance question.
#[cfg(all(test, feature = "flex"))]
mod legacy_sampling_oracle {
    use std::fmt::Write as _;

    use burn::module::Module;
    #[cfg(feature = "training")]
    use burn::tensor::Gradients;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::dynamics::noise::{NoiseKey, StreamId};
    use crate::internal::golden;

    pub(super) fn fnv(hash: &mut u64, word: u32) {
        for byte in word.to_le_bytes() {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Recording uniform source over a seeded `StdRng`, so the oracle sees every draw.
    pub(super) struct Recorder {
        rng: StdRng,
        pub(super) draws: Vec<u32>,
    }

    impl Recorder {
        pub(super) fn new(seed: u64) -> Self {
            Self {
                rng: StdRng::seed_from_u64(seed),
                draws: Vec::new(),
            }
        }

        pub(super) fn uniform(&mut self) -> f32 {
            let value = self.rng.random::<f32>();
            self.draws.push(value.to_bits());
            value
        }

        pub(super) fn summary(&self) -> String {
            let mut hash = 0xcbf2_9ce4_8422_2325;
            for &draw in &self.draws {
                fnv(&mut hash, draw);
            }
            format!("draws={} digest={hash:016x}", self.draws.len())
        }
    }

    pub(super) struct Case {
        pub(super) name: &'static str,
        pub(super) config: DynamicsConfig,
        pub(super) batch: usize,
        pub(super) steps: usize,
        pub(super) mask: Vec<f32>,
        pub(super) features: bool,
        pub(super) warmup: usize,
        pub(super) seed: u64,
    }

    fn config(groups: usize, classes: usize, unimix: f32, reward_bins: usize) -> DynamicsConfig {
        DynamicsConfig {
            hidden: 6,
            groups,
            classes,
            feature: 5,
            obs_dim: 4,
            n_actions: 2,
            unimix,
            reward_bins,
            reward_symlog_range: 3.0,
            ..Default::default()
        }
    }

    pub(super) fn cases() -> Vec<Case> {
        vec![
            Case {
                name: "t1",
                config: config(2, 3, 0.0, 0),
                batch: 2,
                steps: 1,
                mask: vec![1.0, 1.0],
                features: false,
                warmup: 1,
                seed: 11,
            },
            Case {
                name: "t2-overshoot",
                // Zero free bits keep the KL term sensitive to the drawn latents.
                config: DynamicsConfig {
                    free_bits: 0.0,
                    ..config(2, 3, 0.0, 0)
                },
                batch: 2,
                steps: 2,
                mask: vec![1.0; 4],
                features: false,
                warmup: 1,
                seed: 12,
            },
            Case {
                name: "t2-masked-tail-unimix",
                config: config(2, 3, 0.1, 0),
                batch: 2,
                steps: 2,
                mask: vec![1.0, 1.0, 1.0, 0.0],
                features: false,
                warmup: 2,
                seed: 13,
            },
            Case {
                name: "t2-features-twohot",
                // Zero free bits keep the KL term sensitive to the drawn latents.
                config: DynamicsConfig {
                    free_bits: 0.0,
                    ..config(3, 4, 0.25, 5)
                },
                batch: 2,
                steps: 2,
                mask: vec![1.0, 1.0, 1.0, 0.0],
                features: true,
                warmup: 2,
                seed: 14,
            },
            Case {
                name: "t3-singleton-classes",
                config: config(2, 1, 0.0, 0),
                batch: 1,
                steps: 3,
                mask: vec![1.0; 3],
                features: false,
                warmup: 1,
                seed: 15,
            },
        ]
    }

    /// Deterministic, distinct input values in roughly `[-1, 1]`.
    pub(super) fn ramp(len: usize, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|index| (index as f32 * 0.37 + offset).sin() * 0.9)
            .collect()
    }

    pub(super) struct Inputs {
        pub(super) observations: Tensor<3>,
        pub(super) actions: Tensor<3>,
        pub(super) rewards: Tensor<3>,
        pub(super) continues: Tensor<3>,
        pub(super) mask: Tensor<2>,
        pub(super) features: Option<Tensor<3>>,
    }

    pub(super) fn inputs(case: &Case, device: &Device, track: bool) -> Inputs {
        let (b, t, c) = (case.batch, case.steps, &case.config);
        let tensor = |values: Vec<f32>, shape: [usize; 3]| {
            Tensor::<3>::from_data(TensorData::new(values, shape), device)
        };
        let mut actions = vec![0.0; b * t * c.n_actions];
        for row in 0..b * t {
            actions[row * c.n_actions + row % c.n_actions] = 1.0;
        }
        let continues = (0..b * t)
            .map(|row| if row == b * t - 1 { 0.0 } else { 1.0 })
            .collect();
        let observations = tensor(ramp(b * t * c.obs_dim, 0.1), [b, t, c.obs_dim]);
        let features = case
            .features
            .then(|| tensor(ramp(b * t * c.feature, 0.7), [b, t, c.feature]));
        Inputs {
            observations: if track {
                observations.require_grad()
            } else {
                observations
            },
            actions: tensor(actions, [b, t, c.n_actions]),
            rewards: tensor(ramp(b * t, 1.3), [b, t, 1]),
            continues: tensor(continues, [b, t, 1]),
            mask: Tensor::from_data(TensorData::new(case.mask.clone(), [b, t]), device),
            features: if track {
                features.map(Tensor::require_grad)
            } else {
                features
            },
        }
    }

    pub(super) fn model(case: &Case, device: &Device) -> Dynamics {
        Dynamics::new_keyed(
            &case.config,
            device,
            NoiseKey::new(0x5eed_0000 + case.seed),
            StreamId::new(3),
        )
        .expect("oracle model configuration is valid")
    }

    /// The two drivers of the one sequence body: blocking reads, and awaited reads.
    pub(super) const PATHS: [&str; 2] = ["sync", "async"];

    fn run(
        path: &str,
        case: &Case,
        model: &Dynamics,
        inputs: &Inputs,
        recorder: &mut Recorder,
    ) -> SeqLosses {
        let inputs_ref = SequenceInputs {
            observations: &inputs.observations,
            actions: &inputs.actions,
            rewards: &inputs.rewards,
            continues: &inputs.continues,
            mask: &inputs.mask,
        };
        let device = &model.devices()[0];
        let features = inputs.features.as_ref();
        let flex_polls_once = "Flex completes its asynchronous reads on the first poll";
        let losses = match (path, features) {
            ("async", None) => poll_ready(run_sequence_async(
                model,
                &case.config,
                inputs_ref,
                case.warmup,
                || recorder.uniform(),
                device,
            ))
            .expect(flex_polls_once),
            ("async", Some(_)) => poll_ready(run_sequence_body::<AsyncRead>(
                model,
                &case.config,
                inputs_ref,
                features,
                case.warmup,
                || recorder.uniform(),
                device,
            ))
            .expect(flex_polls_once),
            _ => run_sequence_inner(
                model,
                &case.config,
                inputs_ref,
                features,
                case.warmup,
                || recorder.uniform(),
                device,
            ),
        };
        losses.expect("oracle sequence inputs match the model configuration")
    }

    pub(super) fn loss_line(losses: &SeqLosses) -> String {
        let words = [
            ("recon", &losses.recon),
            ("reward", &losses.reward),
            ("kl", &losses.kl),
            ("open_loop", &losses.open_loop),
            ("continue", &losses.continue_loss),
        ];
        let mut line = String::new();
        for (name, value) in words {
            write!(line, " {name}={:08x}", golden::bits(value.clone())[0])
                .expect("writing to a String cannot fail");
        }
        line
    }

    #[test]
    fn a_read_that_stays_pending_is_reported_not_awaited() {
        assert!(poll_ready(std::future::pending::<()>()).is_none());
        assert_eq!(poll_ready(std::future::ready(7)), Some(7));
    }

    #[test]
    #[cfg_attr(
        all(target_arch = "aarch64", any(feature = "simd", feature = "rayon")),
        ignore = "recorded goldens pin scalar Flex kernels; aarch64 SIMD rounds differently"
    )]
    fn legacy_sequence_losses_and_draws_match_the_recorded_oracle() {
        let device = Device::flex();
        for path in PATHS {
            let mut report = String::new();
            for case in cases() {
                let model = model(&case, &device);
                let inputs = inputs(&case, &device, false);
                let mut recorder = Recorder::new(case.seed);
                let losses = run(path, &case, &model, &inputs, &mut recorder);
                assert_eq!(
                    recorder.draws.len(),
                    case.steps * case.batch * case.config.groups,
                    "{}: one draw per batch row and group at every teacher-forced step",
                    case.name
                );
                writeln!(
                    report,
                    "{} {}{}",
                    case.name,
                    recorder.summary(),
                    loss_line(&losses)
                )
                .unwrap();
            }
            println!("{report}");
            golden::assert_report(
                &format!("legacy sequence losses and draws ({path})"),
                &report,
                &[
                    ("x86_64-fma", EXPECTED_SEQUENCE),
                    ("aarch64-neon", EXPECTED_SEQUENCE_AARCH64_NEON),
                ],
            );
        }
    }

    #[cfg(feature = "training")]
    #[test]
    #[cfg_attr(
        all(target_arch = "aarch64", any(feature = "simd", feature = "rayon")),
        ignore = "recorded goldens pin scalar Flex kernels; aarch64 SIMD rounds differently"
    )]
    fn legacy_sequence_gradients_match_the_recorded_oracle() {
        use burn::module::{ModuleVisitor, Param};

        struct Digest<'a> {
            grads: &'a Gradients,
            hash: u64,
            params: usize,
        }
        impl ModuleVisitor for Digest<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.params += 1;
                match param.val().grad(self.grads) {
                    Some(grad) => golden::bits(grad)
                        .into_iter()
                        .for_each(|word| fnv(&mut self.hash, word)),
                    None => fnv(&mut self.hash, u32::MAX),
                }
            }
        }

        let device = Device::flex().autodiff();
        for path in PATHS {
            let mut report = String::new();
            for case in cases() {
                let model = model(&case, &device);
                let inputs = inputs(&case, &device, true);
                let mut recorder = Recorder::new(case.seed);
                let losses = run(path, &case, &model, &inputs, &mut recorder);
                let line = loss_line(&losses);
                let total = losses.recon
                    + losses.reward
                    + losses.kl
                    + losses.open_loop
                    + losses.continue_loss;
                let grads = total.backward();
                let mut digest = Digest {
                    grads: &grads,
                    hash: 0xcbf2_9ce4_8422_2325,
                    params: 0,
                };
                model.visit(&mut digest);
                for input in std::iter::once(&inputs.observations).chain(inputs.features.as_ref()) {
                    let grad = input.grad(&grads).expect("input gradient");
                    for word in golden::bits(grad) {
                        fnv(&mut digest.hash, word);
                    }
                }
                writeln!(
                    report,
                    "{} {}{line} params={} grads={:016x}",
                    case.name,
                    recorder.summary(),
                    digest.params,
                    digest.hash
                )
                .unwrap();
            }
            println!("{report}");
            golden::assert_report(
                &format!("legacy sequence gradients ({path})"),
                &report,
                &[
                    ("x86_64-fma", EXPECTED_GRADIENTS),
                    ("aarch64-neon", EXPECTED_GRADIENTS_AARCH64_NEON),
                ],
            );
        }
    }

    /// The categorical head encodes every reward target, masked rows included, before the first
    /// draw: an invalid target in a masked later row still fails, and now before any draw.
    #[test]
    fn categorical_reward_rejects_an_invalid_masked_target_before_any_draw() {
        let device = Device::flex();
        let case = cases()
            .into_iter()
            .find(|case| case.name == "t2-features-twohot")
            .expect("the oracle has a categorical-reward case");
        assert_eq!(case.mask[3], 0.0, "row (b=1, t=1) is masked");
        let model = model(&case, &device);
        for target in [f32::NAN, f32::INFINITY] {
            let mut inputs = inputs(&case, &device, false);
            let mut rewards = ramp(case.batch * case.steps, 1.3);
            rewards[3] = target;
            inputs.rewards = Tensor::from_data(
                TensorData::new(rewards, [case.batch, case.steps, 1]),
                &device,
            );
            let mut recorder = Recorder::new(case.seed);
            let result = run_sequence_inner(
                &model,
                &case.config,
                SequenceInputs {
                    observations: &inputs.observations,
                    actions: &inputs.actions,
                    rewards: &inputs.rewards,
                    continues: &inputs.continues,
                    mask: &inputs.mask,
                },
                inputs.features.as_ref(),
                case.warmup,
                || recorder.uniform(),
                &device,
            );
            assert!(
                matches!(
                    result,
                    Err(ModelError::InvalidInput(
                        "legacy reward target must be finite"
                    ))
                ),
                "{target}: {result:?}"
            );
            assert!(recorder.draws.is_empty(), "{target}: drew before failing");
        }
    }

    #[test]
    fn episode_boundary_with_later_weighted_row_fails_before_any_draw() {
        let device = Device::flex();
        let case = cases()
            .into_iter()
            .find(|case| case.name == "t2-overshoot")
            .expect("the oracle has a two-step case");
        let model = model(&case, &device);
        let mut inputs = inputs(&case, &device, false);
        inputs.continues = Tensor::from_data(
            TensorData::new(vec![0.0, 1.0, 1.0, 0.0], [case.batch, case.steps, 1]),
            &device,
        );
        let mut recorder = Recorder::new(case.seed);
        let result = run_sequence_inner(
            &model,
            &case.config,
            SequenceInputs {
                observations: &inputs.observations,
                actions: &inputs.actions,
                rewards: &inputs.rewards,
                continues: &inputs.continues,
                mask: &inputs.mask,
            },
            None,
            case.warmup,
            || recorder.uniform(),
            &device,
        );
        assert!(
            matches!(
                result,
                Err(ModelError::InvalidInput(
                    "legacy sequence window crosses an episode boundary"
                ))
            ),
            "{result:?}"
        );
        assert!(recorder.draws.is_empty(), "drew before failing");
    }

    #[test]
    fn terminal_last_step_and_masked_later_rows_are_valid() {
        let device = Device::flex();
        let case = cases()
            .into_iter()
            .find(|case| case.name == "t2-overshoot")
            .expect("the oracle has a two-step case");
        let model = model(&case, &device);
        for (continues, mask) in [
            (vec![1.0, 0.0, 1.0, 0.0], case.mask.clone()),
            (vec![0.0, 1.0, 1.0, 0.0], vec![1.0, 0.0, 1.0, 1.0]),
        ] {
            let mut inputs = inputs(&case, &device, false);
            inputs.continues = Tensor::from_data(
                TensorData::new(continues, [case.batch, case.steps, 1]),
                &device,
            );
            inputs.mask =
                Tensor::from_data(TensorData::new(mask, [case.batch, case.steps]), &device);
            let mut recorder = Recorder::new(case.seed);
            run_sequence_inner(
                &model,
                &case.config,
                SequenceInputs {
                    observations: &inputs.observations,
                    actions: &inputs.actions,
                    rewards: &inputs.rewards,
                    continues: &inputs.continues,
                    mask: &inputs.mask,
                },
                None,
                case.warmup,
                || recorder.uniform(),
                &device,
            )
            .expect("terminal end and masked later row are valid");
            assert_eq!(
                recorder.draws.len(),
                case.steps * case.batch * case.config.groups
            );
        }
    }

    /// The `[batch, steps, bins]` targets hold, at `[b, t]`, the codec's encoding of reward
    /// `[b, t]`, so a per-step slice is the per-step encoding the loss read before.
    #[test]
    fn two_hot_targets_match_the_per_row_codec() {
        let device = Device::flex();
        let codec = Twohot::new(5, 3.0);
        let (batch, steps) = (2, 3);
        let values = ramp(batch * steps, 1.3);
        let rewards =
            Tensor::<3>::from_data(TensorData::new(values.clone(), [batch, steps, 1]), &device);
        let encoded = poll_ready(two_hot_targets::<SyncRead>(&rewards, &codec, &device))
            .expect("synchronous reads complete on the first poll")
            .unwrap();
        assert_eq!(encoded.dims(), [batch, steps, 5]);
        for t in 0..steps {
            let slice = golden::bits(core::slice_step(&encoded, t, 5));
            let mut expected = Vec::new();
            for b in 0..batch {
                let mut out = vec![0.0f32; 5];
                codec.encode_into(values[b * steps + t], &mut out).unwrap();
                expected.extend(out.into_iter().map(f32::to_bits));
            }
            assert_eq!(slice, expected, "step {t}");
        }
    }

    const EXPECTED_SEQUENCE: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafea open_loop=00000000 continue=3f4e87bb\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70\n";
    const EXPECTED_SEQUENCE_AARCH64_NEON: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafea open_loop=00000000 continue=3f4e87bb\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70\n";
    // The two multi-step cases that encode inside the loss carry their per-step digests:
    // pass 1 encodes each step inside the loop, as Oniro's sequence loss does, so the
    // encoder gradients accumulate in the consumer's order. Every loss is unchanged.
    #[cfg(feature = "training")]
    const EXPECTED_GRADIENTS: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8 params=30 grads=32bfcaa13f9e1212\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266 params=30 grads=75739b096397b3da\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8 params=30 grads=92d67278b61f96ef\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafe8 open_loop=00000000 continue=3f4e87bb params=30 grads=681781f1a428e48e\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70 params=30 grads=8d6478b5e5f0bf08\n";
    #[cfg(feature = "training")]
    const EXPECTED_GRADIENTS_AARCH64_NEON: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8 params=30 grads=2bd796544e4a8ed9\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266 params=30 grads=5a12d6069c472536\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8 params=30 grads=5eb4b874b2d98f05\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafe8 open_loop=00000000 continue=3f4e87bb params=30 grads=b3ec673723af2f25\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70 params=30 grads=c994edfe8f3a44b9\n";
}

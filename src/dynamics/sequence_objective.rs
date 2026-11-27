//! Five-term dynamics model sequence objective over [`super::core`], exposed through
//! [`super::model::Model::sequence_objective_losses`] and [`crate::unstable::run_sequence`]. The
//! open-loop diagnostic is [`crate::unstable::model_horizon_error`].

use std::task::{Context, Poll, Waker};

use burn::backend::ExecutionError;
use burn::tensor::{Device, Tensor, TensorData, activation};

use super::core::{self, Dynamics, DynamicsConfig, StepInputs};
use crate::distributions;
use crate::error::ModelError;
use crate::twohot::{Twohot, TwohotError};

/// Upweight the rare terminal ("fall") class in the continuation BCE.
const CONTINUE_POS_WEIGHT: f64 = 15.0;

/// Single-episode `[batch, steps, ·]` inputs to [`run_sequence`], all on one device. The mask
/// weights losses only. Masked rows still compute and advance state. A zero continuation marks a
/// terminal transition, so later steps in that row must have zero mask.
#[derive(Clone, Copy, Debug)]
pub struct SequenceInputs<'a> {
    /// `[batch, steps, obs_dim]` observations.
    pub observations: &'a Tensor<3>,
    /// `[batch, steps, n_actions]` actions in the family's encoding (one-hot for discrete), taken
    /// from each row's state.
    pub actions: &'a Tensor<3>,
    /// `[batch, steps, 1]` raw transition rewards.
    pub rewards: &'a Tensor<3>,
    /// `[batch, steps, 1]` continuation targets: `0` at episode end, `1` otherwise.
    pub continues: &'a Tensor<3>,
    /// `[batch, steps]` binary loss weights. Zero-weight rows still advance recurrent state.
    pub mask: &'a Tensor<2>,
}

/// Masked sequence losses, each a one-element tensor on the model graph. Reconstruction, reward,
/// KL, and continuation divide by `max(mask_sum, 1)`. Open-loop divides by the predicted-row mask
/// sum with the same floor.
#[derive(Debug)]
pub struct SeqLosses {
    /// Feature-mean squared reconstruction error.
    pub recon: Tensor<1>,
    /// Reward loss over `[h_t, z_t, a_t]`: squared error for the scalar head, symlog two-hot
    /// cross-entropy for the categorical head.
    pub reward: Tensor<1>,
    /// Balanced posterior-prior KL with the summed free-bits floor.
    pub kl: Tensor<1>,
    /// Free-running reconstruction after posterior warmup and prior rollout.
    pub open_loop: Tensor<1>,
    /// Continuation binary cross-entropy.
    pub continue_loss: Tensor<1>,
}

/// Compute masked losses for single-episode sequences. The teacher-forced pass computes
/// reconstruction, reward and KL. Overshoot warms up on posterior latents, then rolls the prior.
/// Both start at `h_0 = 0`. Each nonfinal step advances the GRU after the posterior. Without
/// precomputed features, observations are encoded in step order.
///
/// `uniform` supplies `[0, 1)` draws once per row and latent group at every teacher-forced step,
/// including masked rows, in [`straight_through_unimix`](crate::unstable::straight_through_unimix)
/// order. Overshoot draws nothing. The mask weights losses only. All rows are computed, sampled and
/// advanced. A zero continuation marks a terminal transition, so later rows must have zero mask.
/// A terminal at the final step is valid.
///
/// # Errors
///
/// Returns:
/// - [`ModelError::Shape`] for dimensions inconsistent with `config` or the observation batch and
///   step counts.
/// - [`ModelError::InvalidInput`] if a window crosses an episode boundary before a later weighted
///   row, or if any categorical reward target is non-finite, including masked rows.
/// - [`ModelError::Limit`] if two-hot targets exceed `usize`.
/// - [`ModelError::TensorReadback`] if host readback fails.
///
/// Shape, boundary and categorical target checks run before any draw.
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

/// Async-readback version of [`run_sequence`] for backends without synchronous reads, including
/// browser WebGPU. It preserves device operations and draw order. Synchronous backends return
/// identical losses.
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

/// Synchronous [`run_sequence`] implementation, optionally using precomputed
/// `[batch, steps, feature]` encoder features.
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

    // The teacher-forced pass also evaluates the reward and continuation heads.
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
    // Use the teacher-forced pass's initial state and GRU order.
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

/// Compare open-loop predictions after `warmup` posterior steps. `rolled` advances the prior at
/// each horizon. `frozen` decodes the last observed state at every horizon. Both use the same
/// decoder, so their mean-MSE curves share its reconstruction floor. Returns `(rolled, frozen)`.
///
/// # Errors
///
/// Returns [`ModelError::InvalidInput`] when `warmup == 0`, [`ModelError::Shape`] when tensors
/// disagree with `config` or each other, or `warmup + horizon` exceeds the sequence length, and
/// [`ModelError::TensorReadback`] when a curve value cannot be read back.
///
/// Uses the same `h_0 = 0` recurrence as [`run_sequence`].
///
/// # Panics
///
/// Burn tensor operations may panic when model widths disagree with `config` or tensors are not on
/// `device`.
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
            let frozen_hat = frozen_pred
                .clone()
                .expect("frozen prediction captured during warmup");
            frozen[t - warmup] = scalar(mse(frozen_hat, obs_t), "model horizon error")?;
            z
        };

        if t + 1 < steps {
            // Use the action leaving state `t`, then advance to `h_{t+1}`. Any reward or
            // continuation diagnostic must use the same action.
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

/// Checks sequence-loss draw order and loss bits on fixed inputs. With `training`, it also
/// checks parameter and input gradients.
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

    /// Records every draw from a seeded `StdRng`.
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

    /// Blocking and awaited readback drivers for the shared sequence body.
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

    /// Encoded target slices match the codec's per-reward encoding.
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
    // Multi-step cases pin encoder gradient accumulation order.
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

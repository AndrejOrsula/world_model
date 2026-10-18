#![allow(deprecated, dead_code, private_interfaces)]

//! The latent dynamics model: a deterministic
//! GRU state `h` + a grouped-categorical stochastic latent `z` (prior predicts
//! `z` from `h`; posterior from `h` + the encoded observation), with decoder,
//! action-conditioned reward and continuation heads. Trained with teacher-forced reconstruction +
//! KL(posterior‖prior) + a free-running latent-overshoot term.
//!
//! START-STATE CONVENTION (`h_0 = 0`), crate-wide and load-bearing. Every recursion over the
//! dynamics model — the two training passes in [`run_sequence`] and its async twin, the
//! [`model_horizon_error`] diagnostic, action selection, the replay-prefix recursion that
//! `world_model::sample_start_states` roots imagination with, and the GPU-resident collectors —
//! reads its first posterior at the zero recurrent state and only then advances
//! `h_{t+1} = GRU(z_t, a_t; h_t)`. Note what that does and does not say about imagination since A
//! rollout's root is a mid-episode state at recurrent depth `min(t, imag_root_prefix)`, because
//! rooting an arbitrary replay row at `h = 0` claimed a depth the deployed policy never had there;
//! the recursion that recovers it still starts at `h = 0`, at the prefix's first row. The
//! convention is about where a recursion begins, not where imagination starts from. This crate uses
//! the unprimed convention: resident collectors reset recurrent state with a multiplicative mask
//! (`h.mul(keep)`), which represents zero and no other initial state.

use burn::module::Module;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor, TensorData};
use rand::RngExt;
use rand::rand_core::RngCore;

use crate::distributions::{
    continue_bce, kl_balanced_unimix, soft_latent_unimix, straight_through_unimix_with_uniform,
};
use crate::internal::nn::{ConvEncoder, GruCell, LatentEncoder, Mlp};
use crate::twohot::Twohot;

/// Upweight the rare terminal ("fall") class in the continuation BCE.
const CONTINUE_POS_WEIGHT: f64 = 15.0;

#[derive(Clone, Debug)]
pub struct DynamicsConfig {
    pub hidden: usize,
    pub groups: usize,
    pub classes: usize,
    pub feature: usize,
    /// Free-bits floor applied to the KL SUMMED over groups (a single budget for
    /// the whole latent — not per group).
    pub free_bits: f64,
    pub kl_balance: f64,
    pub kl_scale: f64,
    /// Observation / action dimensionality. These are ENV-derived runtime shapes
    /// (set from the env spec by the trainer, not hand-tuned); the defaults match
    /// CartPole (4 / 2) so `..DynamicsConfig::default()` stays convenient.
    pub obs_dim: usize,
    pub n_actions: usize,
    /// `Some((C, H, W))` uses a Conv2d encoder over a flat stacked-image observation
    /// (`obs_dim == C*H*W`); `None` (the default) uses the MLP vector encoder. The
    /// decoder still reconstructs the flat `obs_dim` either way.
    pub pixel: Option<(usize, usize, usize)>,

    // --- Optional variants: each option defaults to the original behaviour -----------
    /// Unimix: mix this fraction of a uniform categorical into the latent's softmax
    /// (`(1-u)·softmax + u/classes`), to keep the prior from collapsing.
    /// `0.0` (default) = the original pure softmax (byte-identical).
    pub unimix: f32,
    /// Reward head: `0`/`1` => scalar-MSE reward prediction (original). `>= 2` => a symlog +
    /// two-hot categorical reward head with this many bins.
    pub reward_bins: usize,
    /// Symlog-space half-range for the two-hot reward bins (ignored for the scalar head).
    pub reward_symlog_range: f32,
}

impl Default for DynamicsConfig {
    fn default() -> Self {
        Self {
            hidden: 128,
            groups: 8,
            classes: 8,
            feature: 128,
            free_bits: 0.1,
            kl_balance: 0.8,
            kl_scale: 0.2,
            obs_dim: 4,
            n_actions: 2,
            pixel: None,
            unimix: 0.0,
            reward_bins: 0,
            reward_symlog_range: 6.0,
        }
    }
}

impl DynamicsConfig {
    pub fn latent_dim(&self) -> usize {
        self.groups * self.classes
    }

    /// Reward-head output width: `1` for the scalar-MSE head (`reward_bins` 0/1, the
    /// original), or `reward_bins` for the symlog two-hot categorical head.
    pub fn reward_out_dim(&self) -> usize {
        if self.reward_bins >= 2 {
            self.reward_bins
        } else {
            1
        }
    }

    /// The symlog two-hot reward codec when the categorical head is enabled
    /// (`reward_bins >= 2`), else `None` (the scalar head). Cheap + deterministic +
    /// host-side, so it is rebuilt at each call site rather than stored in the
    /// `#[derive(Module)]` [`Dynamics`]. Consumed by the CONTINUOUS training loss
    /// ([`run_sequence`]) and imagination decode; the discrete path keeps the scalar head.
    pub fn reward_twohot(&self) -> Option<Twohot> {
        (self.reward_bins >= 2).then(|| Twohot::new(self.reward_bins, self.reward_symlog_range))
    }

    // Reward-head compatibility is resolved by the consumer.
}

/// Latent dynamics model (deterministic GRU state + grouped
/// categorical stochastic latent).
#[derive(Module, Debug)]
pub struct Dynamics {
    pub encoder: LatentEncoder,
    pub gru: GruCell,
    pub prior: Mlp,
    pub posterior: Mlp,
    pub decoder: Mlp,
    /// Predicts reward from the current latent state and the action leaving it: `[h, z, a]`.
    pub reward: Mlp,
    /// Predicts P(continue) = sigmoid(logit) from `[h, z, a]` — the
    /// action-conditioned termination signal that carries CartPole's control reward.
    pub continue_head: Mlp,
}

impl Dynamics {
    pub fn new(config: &DynamicsConfig, device: &Device) -> Self {
        let latent = config.latent_dim();
        let h = config.hidden;
        Self {
            encoder: match config.pixel {
                Some((c, h, w)) => {
                    LatentEncoder::Pixel(ConvEncoder::new(c, h, w, config.feature, device))
                }
                None => LatentEncoder::Vector(Mlp::new(
                    config.obs_dim,
                    config.feature,
                    config.feature,
                    device,
                )),
            },
            gru: GruCell::new(latent + config.n_actions, h, device),
            prior: Mlp::new(h, h, latent, device),
            posterior: Mlp::new(h + config.feature, h, latent, device),
            decoder: Mlp::new(h + latent, h, config.obs_dim, device),
            // Reward and continuation are paired with the current replay tuple `(s_t, a_t, r_t,
            // c_t)`, so their input includes the action executed from the current latent state.
            reward: Mlp::new(
                h + latent + config.n_actions,
                h,
                config.reward_out_dim(),
                device,
            ),
            continue_head: Mlp::new(h + latent + config.n_actions, h, 1, device),
        }
    }

    /// Construct every parameter from host-generated path-indexed keyed values.
    /// Parameter paths and flat tensor indices, not construction order, identify draws. The
    /// version 1 path set is `encoder.vector.fc1/fc2`, or pixel `encoder.conv1/conv2/head`,
    /// followed by `gru.update/reset/candidate`, `prior`, `posterior`, `decoder`, `reward`, and
    /// `continue_head`; every MLP has `fc1` and `fc2`, each with `weight` and `bias`. Tensor
    /// elements use their row-major flat index. Renaming a path intentionally changes its stream.
    pub(crate) fn new_keyed(
        config: &DynamicsConfig,
        device: &Device,
        key: super::noise::NoiseKey,
        stream: super::noise::StreamId,
    ) -> Self {
        validate_keyed_parameter_paths(config.pixel.is_some());
        let latent = config.latent_dim();
        let h = config.hidden;
        Self {
            encoder: match config.pixel {
                Some((channels, height, width)) => LatentEncoder::Pixel(ConvEncoder::new_keyed(
                    channels,
                    height,
                    width,
                    config.feature,
                    device,
                    key,
                    stream,
                    "encoder",
                )),
                None => LatentEncoder::Vector(Mlp::new_keyed(
                    config.obs_dim,
                    config.feature,
                    config.feature,
                    device,
                    key,
                    stream,
                    "encoder.vector",
                )),
            },
            gru: GruCell::new_keyed(latent + config.n_actions, h, device, key, stream),
            prior: Mlp::new_keyed(h, h, latent, device, key, stream, "prior"),
            posterior: Mlp::new_keyed(
                h + config.feature,
                h,
                latent,
                device,
                key,
                stream,
                "posterior",
            ),
            decoder: Mlp::new_keyed(
                h + latent,
                h,
                config.obs_dim,
                device,
                key,
                stream,
                "decoder",
            ),
            reward: Mlp::new_keyed(
                h + latent + config.n_actions,
                h,
                config.reward_out_dim(),
                device,
                key,
                stream,
                "reward",
            ),
            continue_head: Mlp::new_keyed(
                h + latent + config.n_actions,
                h,
                1,
                device,
                key,
                stream,
                "continue_head",
            ),
        }
    }

    /// Predict the reward and continuation logit for the current replay/imagination tuple.
    /// Keeping the concatenation here makes it impossible for sequence and imagination callers to
    /// accidentally return to a state-only head input.
    pub(crate) fn reward_continue(
        &self,
        state: Tensor<2>,
        action: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let state_action = Tensor::cat(vec![state, action], 1);
        (
            self.reward.forward(state_action.clone()),
            self.continue_head.forward(state_action),
        )
    }
}

fn keyed_parameter_paths(pixel: bool) -> Vec<String> {
    fn linear(paths: &mut Vec<String>, prefix: &str) {
        paths.extend(
            ["weight", "bias"]
                .into_iter()
                .map(|leaf| format!("{prefix}.{leaf}")),
        );
    }
    fn mlp(paths: &mut Vec<String>, prefix: &str) {
        linear(paths, &format!("{prefix}.fc1"));
        linear(paths, &format!("{prefix}.fc2"));
    }
    fn conv(paths: &mut Vec<String>, prefix: &str) {
        paths.extend(
            ["weight", "bias"]
                .into_iter()
                .map(|leaf| format!("{prefix}.{leaf}")),
        );
    }

    let mut paths = Vec::new();
    if pixel {
        conv(&mut paths, "encoder.conv1");
        conv(&mut paths, "encoder.conv2");
        linear(&mut paths, "encoder.head");
    } else {
        mlp(&mut paths, "encoder.vector");
    }
    for prefix in ["gru.update", "gru.reset", "gru.candidate"] {
        linear(&mut paths, prefix);
    }
    for prefix in ["prior", "posterior", "decoder", "reward", "continue_head"] {
        mlp(&mut paths, prefix);
    }
    paths
}

fn validate_keyed_parameter_paths(pixel: bool) {
    let paths = keyed_parameter_paths(pixel);
    let unique: std::collections::HashSet<_> = paths
        .iter()
        .map(|path| super::noise::parameter_path_id(path))
        .collect();
    assert_eq!(
        unique.len(),
        paths.len(),
        "keyed initialization parameter identifiers collide"
    );
}

#[cfg(test)]
mod keyed_path_tests {
    use super::*;

    #[test]
    fn documented_vector_and_pixel_path_sets_are_distinct_and_order_independent() {
        let vector = keyed_parameter_paths(false);
        let pixel = keyed_parameter_paths(true);
        for paths in [&vector, &pixel] {
            let unique: std::collections::HashSet<_> = paths
                .iter()
                .map(|path| super::super::noise::parameter_path_id(path))
                .collect();
            assert_eq!(unique.len(), paths.len());
        }
        assert_eq!(vector.len(), 30);
        assert_eq!(pixel.len(), 32);

        let key = super::super::noise::NoiseKey::new(101);
        let stream = super::super::noise::StreamId::new(0x494e_4954);
        for paths in [&vector, &pixel] {
            let forward: std::collections::BTreeMap<_, _> = paths
                .iter()
                .map(|path| {
                    let values = (0..8)
                        .map(|index| {
                            super::super::noise::parameter_uniform(
                                key, stream, path, index, -1.0, 1.0,
                            )
                            .to_bits()
                        })
                        .collect::<Vec<_>>();
                    (path.clone(), values)
                })
                .collect();
            let reverse: std::collections::BTreeMap<_, _> = paths
                .iter()
                .rev()
                .map(|path| {
                    let values = (0..8)
                        .map(|index| {
                            super::super::noise::parameter_uniform(
                                key, stream, path, index, -1.0, 1.0,
                            )
                            .to_bits()
                        })
                        .collect::<Vec<_>>();
                    (path.clone(), values)
                })
                .collect();
            assert_eq!(forward, reverse);
        }
    }
}

/// Shared weighted mean-field scorer step used by the fitting binary and parity tests.
pub fn mean_field_score_step(
    model: &Dynamics,
    config: &DynamicsConfig,
    hidden: Tensor<2>,
) -> (Tensor<2>, Tensor<2>) {
    let batch = hidden.dims()[0];
    let logits =
        model
            .prior
            .forward(hidden.clone())
            .reshape([batch, config.groups, config.classes]);
    let latent = burn::tensor::activation::softmax(logits, 2).reshape([batch, config.latent_dim()]);
    let observation = model
        .decoder
        .forward(Tensor::cat(vec![hidden, latent.clone()], 1));
    (latent, observation)
}

/// Per-step prediction losses, accumulated over a (masked) sequence.
pub struct SeqLosses {
    pub recon: Tensor<1>,
    pub reward: Tensor<1>,
    pub kl: Tensor<1>,
    /// Free-running (latent-overshooting) reconstruction: warmup on the
    /// posterior, then roll the PRIOR and reconstruct against truth — trains the
    /// prior+decoder for the multi-step open-loop prediction the eval measures.
    pub open_loop: Tensor<1>,
    /// Continuation BCE (predict survival vs the fall) — the control signal.
    pub continue_loss: Tensor<1>,
}

/// V1 standalone objective: current-observation reconstruction plus balanced KL.
/// This stays separate from the compatibility learner's reward, continuation,
/// and prior-overshooting terms.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruction_kl(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    mask: &Tensor<2>,
    reset_before_current: &Tensor<2>,
    features: Option<&Tensor<3>>,
    noise: super::noise::Noise,
    valid_rows: usize,
    device: &Device,
) -> Result<(Tensor<1>, Tensor<1>), crate::error::ModelError> {
    let [batch, steps, _] = observations.dims();
    let draw_count = batch
        .checked_mul(config.groups)
        .ok_or(crate::error::ModelError::Limit {
            what: "dynamics model categorical draws",
        })?;
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    let mut reconstruction = Tensor::<1>::zeros([1], device);
    let mut kl = Tensor::<1>::zeros([1], device);

    for t in 0..steps {
        let valid = mask_col(mask, t);
        let reset = mask_col(reset_before_current, t) * valid.clone();
        let reset = reset.reshape([batch, 1]);
        h = h.mul(reset.neg().add_scalar(1.0));
        let observation = slice_step(observations, t, config.obs_dim);
        let feature = features.map_or_else(
            || model.encoder.forward(observation.clone()),
            |features| slice_step(features, t, config.feature),
        ) * valid.clone().reshape([batch, 1]);
        let prior_logits =
            model
                .prior
                .forward(h.clone())
                .reshape([batch, config.groups, config.classes]);
        let post_logits = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([batch, config.groups, config.classes]);
        let probs = soft_latent_unimix(post_logits.clone(), config.unimix).reshape([
            batch,
            config.groups,
            config.classes,
        ]);
        let step = u64::try_from(t).map_err(|_| crate::error::ModelError::Limit {
            what: "dynamics model categorical draw step",
        })?;
        let draws = super::noise::inference_uniforms(
            noise,
            draw_count,
            step,
            0,
            super::noise::NoisePurpose::Observe,
            device,
        );
        let z = (super::model::sample_categorical(probs.clone(), draws)
            + (probs.clone() - probs.detach()))
        .reshape([batch, config.latent_dim()]);
        let reconstruction_hat = model
            .decoder
            .forward(Tensor::cat(vec![h.clone(), z.clone()], 1));
        reconstruction =
            reconstruction + (per_lane_mse(reconstruction_hat, observation) * valid.clone()).sum();
        kl = kl
            + (kl_balanced_unimix(
                post_logits,
                prior_logits,
                config.free_bits,
                config.kl_balance,
                config.unimix,
            ) * valid.clone())
            .sum();

        if t + 1 < steps {
            let action = slice_step(actions, t, config.n_actions);
            let next_h = model.gru.step(Tensor::cat(vec![z, action], 1), h.clone());
            let active = valid.reshape([batch, 1]);
            h = next_h.mul(active.clone()) + h.mul(active.neg().add_scalar(1.0));
        }
    }

    let valid_count = valid_rows as f32;
    Ok((
        reconstruction.mul_scalar(1.0 / valid_count),
        kl.mul_scalar(1.0 / valid_count),
    ))
}

/// Mean-squared error over all elements (used for the scalar eval metrics).
fn mse<const D: usize>(prediction: Tensor<D>, target: Tensor<D>) -> Tensor<1> {
    (prediction - target).powf_scalar(2.0).mean()
}

fn slice_step(seq: &Tensor<3>, t: usize, width: usize) -> Tensor<2> {
    let [batch, _, _] = seq.dims();
    seq.clone()
        .slice([0..batch, t..t + 1, 0..width])
        .squeeze_dim::<2>(1)
}

/// Per-lane mean over the feature dim -> `[batch]` (the per-step, per-lane MSE).
fn per_lane_mse(prediction: Tensor<2>, target: Tensor<2>) -> Tensor<1> {
    let [batch, _] = prediction.dims();
    (prediction - target)
        .powf_scalar(2.0)
        .mean_dim(1)
        .reshape([batch])
}

/// Per-lane reward-head loss `[batch]`: scalar MSE when `codec` is `None` (the original
/// path — byte-identical), or symlog two-hot cross-entropy
/// `-(twohot(symlog(r)) · log_softmax(logits))` when the categorical head is enabled.
/// The `Some` branch reads the raw reward targets to host to build the two-hot vectors;
/// only ever taken on the native CPU continuous path (`reward_bins >= 2`), never on wasm.
fn reward_loss_per_lane(
    prediction: Tensor<2>, // [batch, 1] scalar | [batch, bins] logits
    target: Tensor<2>,     // [batch, 1] raw reward
    codec: Option<&Twohot>,
    device: &Device,
) -> Tensor<1> {
    match codec {
        None => per_lane_mse(prediction, target),
        Some(codec) => {
            let [batch, _] = prediction.dims();
            let bins = codec.bins();
            let targets = target
                .into_data()
                .try_to_vec::<f32>()
                .expect("reward target export");
            let mut two_hot = vec![0.0f32; batch * bins];
            for b in 0..batch {
                codec.encode_into(targets[b], &mut two_hot[b * bins..b * bins + bins]);
            }
            let two_hot = Tensor::<2>::from_data(TensorData::new(two_hot, [batch, bins]), device);
            (log_softmax(prediction, 1) * two_hot)
                .sum_dim(1)
                .neg()
                .reshape([batch])
        }
    }
}

fn mask_col(mask: &Tensor<2>, t: usize) -> Tensor<1> {
    let [batch, _] = mask.dims();
    mask.clone().slice([0..batch, t..t + 1]).reshape([batch])
}

fn mask_sum(mask: Tensor<2>) -> f32 {
    mask.sum()
        .into_data()
        .try_to_vec::<f32>()
        .expect("mask sum export")[0]
        .max(1.0)
}

/// Run the dynamics model over one batch of (padded) sequences and accumulate the masked,
/// valid-step-normalised losses. Two passes share the model params:
/// 1. **teacher-forced** (posterior every step): recon + reward + KL — learns the
///    representation and the 1-step dynamics.
/// 2. **free-running overshoot**: `overshoot_warmup` posterior steps, then roll
///    the PRIOR (soft latent) and reconstruct against truth — learns multi-step
///    open-loop prediction, closing the teacher-forcing/free-running gap.
///
/// Both passes follow the module's `h_0 = 0` start-state convention (see the module docs): the
/// first posterior is read at `h = 0` and the GRU advance that produces `h_{t+1}` sits at the END
/// of each loop body.
#[allow(clippy::too_many_arguments)]
pub fn run_sequence<R: RngCore + ?Sized>(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>, // [batch, seq, OBS_DIM]
    actions: &Tensor<3>,      // [batch, seq, N_ACTIONS] one-hot
    rewards: &Tensor<3>,      // [batch, seq, 1]
    continues: &Tensor<3>,    // [batch, seq, 1] {0 = fall at this step, 1 = survive}
    mask: &Tensor<2>,         // [batch, seq] {0,1}
    overshoot_warmup: usize,
    rng: &mut R,
    device: &Device,
) -> SeqLosses {
    run_sequence_inner(
        model,
        config,
        observations,
        actions,
        rewards,
        continues,
        mask,
        None,
        overshoot_warmup,
        || rng.random::<f32>(),
        device,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sequence_with_source(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    rewards: &Tensor<3>,
    continues: &Tensor<3>,
    mask: &Tensor<2>,
    overshoot_warmup: usize,
    source: &mut impl super::noise::UniformSource,
    device: &Device,
) -> SeqLosses {
    run_sequence_with_features_source(
        model,
        config,
        observations,
        actions,
        rewards,
        continues,
        mask,
        None,
        overshoot_warmup,
        source,
        device,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sequence_with_features_source(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    rewards: &Tensor<3>,
    continues: &Tensor<3>,
    mask: &Tensor<2>,
    features: Option<&Tensor<3>>,
    overshoot_warmup: usize,
    source: &mut impl super::noise::UniformSource,
    device: &Device,
) -> SeqLosses {
    run_sequence_inner(
        model,
        config,
        observations,
        actions,
        rewards,
        continues,
        mask,
        features,
        overshoot_warmup,
        || source.uniform_f32(),
        device,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sequence_inner(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    rewards: &Tensor<3>,
    continues: &Tensor<3>,
    mask: &Tensor<2>,
    features: Option<&Tensor<3>>,
    overshoot_warmup: usize,
    mut uniform: impl FnMut() -> f32,
    device: &Device,
) -> SeqLosses {
    let [batch, seq_len, _] = observations.dims();
    let latent = config.latent_dim();

    // `h_0 = 0`: the first posterior is read at the ZERO recurrent state, matching every acting /
    // imagination recursion in the crate (see the module's start-state convention).
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);

    let mut recon = Tensor::<1>::zeros([1], device);
    let mut reward = Tensor::<1>::zeros([1], device);
    let mut kl = Tensor::<1>::zeros([1], device);
    let mut continue_acc = Tensor::<1>::zeros([1], device);

    // --- pass 1: teacher-forced (posterior) ---
    for t in 0..seq_len {
        let obs_t = slice_step(observations, t, config.obs_dim);
        let feature = features.map_or_else(
            || model.encoder.forward(obs_t.clone()),
            |features| slice_step(features, t, features.dims()[2]),
        );

        let prior_logits =
            model
                .prior
                .forward(h.clone())
                .reshape([batch, config.groups, config.classes]);
        let post_logits = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([batch, config.groups, config.classes]);

        let z = straight_through_unimix_with_uniform(
            post_logits.clone(),
            device,
            config.unimix,
            &mut uniform,
        )
        .reshape([batch, latent]);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let action_t = slice_step(actions, t, config.n_actions);

        let obs_hat = model.decoder.forward(state.clone());
        let (reward_hat, continue_logit) = model.reward_continue(state, action_t.clone());
        let reward_t = slice_step(rewards, t, 1);
        let continue_t = slice_step(continues, t, 1);

        let mask_t = mask_col(mask, t);
        recon = recon + (per_lane_mse(obs_hat, obs_t) * mask_t.clone()).sum();
        reward = reward
            + (reward_loss_per_lane(
                reward_hat,
                reward_t,
                config.reward_twohot().as_ref(),
                device,
            ) * mask_t.clone())
            .sum();
        continue_acc = continue_acc
            + (continue_bce(continue_logit, continue_t, CONTINUE_POS_WEIGHT) * mask_t.clone())
                .sum();
        kl = kl
            + (kl_balanced_unimix(
                post_logits,
                prior_logits,
                config.free_bits,
                config.kl_balance,
                config.unimix,
            ) * mask_t)
                .sum();

        // Advance to `h_{t+1} = GRU(z_t, a_t; h_t)` for the NEXT step's posterior. Skipped on the
        // final step, which has no reader — the pass applies the GRU exactly `seq_len - 1` times.
        if t + 1 < seq_len {
            let gru_in = Tensor::cat(vec![z, action_t], 1);
            h = model.gru.step(gru_in, h);
        }
    }

    let valid = mask_sum(mask.clone());
    let recon = recon.mul_scalar(1.0 / valid);
    let reward = reward.mul_scalar(1.0 / valid);
    let kl = kl.mul_scalar(1.0 / valid);
    let continue_loss = continue_acc.mul_scalar(1.0 / valid);

    // --- pass 2: free-running overshoot (prior rollout) ---
    // Same `h_0 = 0` start state and same end-of-body GRU advance as pass 1.
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    let mut open_loop = Tensor::<1>::zeros([1], device);

    for t in 0..seq_len {
        let z = if t < overshoot_warmup {
            let feature = features.map_or_else(
                || {
                    model
                        .encoder
                        .forward(slice_step(observations, t, config.obs_dim))
                },
                |features| slice_step(features, t, features.dims()[2]),
            );
            let post_logits = model
                .posterior
                .forward(Tensor::cat(vec![h.clone(), feature], 1))
                .reshape([batch, config.groups, config.classes]);
            soft_latent_unimix(post_logits, config.unimix)
        } else {
            let prior_logits =
                model
                    .prior
                    .forward(h.clone())
                    .reshape([batch, config.groups, config.classes]);
            let z = soft_latent_unimix(prior_logits, config.unimix);
            let obs_hat = model
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1));
            let obs_t = slice_step(observations, t, config.obs_dim);
            let mask_t = mask_col(mask, t);
            open_loop = open_loop + (per_lane_mse(obs_hat, obs_t) * mask_t).sum();
            z
        };

        if t + 1 < seq_len {
            let gru_in = Tensor::cat(vec![z, slice_step(actions, t, config.n_actions)], 1);
            h = model.gru.step(gru_in, h);
        }
    }

    // normalise the overshoot by the number of valid PREDICTED steps.
    let predicted_valid = if overshoot_warmup < seq_len {
        mask_sum(mask.clone().slice([0..batch, overshoot_warmup..seq_len]))
    } else {
        1.0
    };
    let open_loop = open_loop.mul_scalar(1.0 / predicted_valid);

    SeqLosses {
        recon,
        reward,
        kl,
        open_loop,
        continue_loss,
    }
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
/// `warmup >= 1` is REQUIRED: the frozen ablation is the decode of the LAST OBSERVED
/// step, and it is captured only inside the `t < warmup` branch — with `warmup == 0`
/// the predict branch runs at `t == 0` with nothing captured.
///
/// Uses the module's `h_0 = 0` start-state convention, i.e. the SAME recursion
/// [`run_sequence`] trains: the diagnostic must measure the model at the states the loss
/// actually fit, not one GRU application away from them.
pub fn model_horizon_error(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    warmup: usize,
    horizon: usize,
    device: &Device,
) -> (Vec<f32>, Vec<f32>) {
    // Enforced, not assumed: with `warmup == 0` the capture below never runs and the first predict
    // step would die on `frozen_pred`'s `expect` — a confusing failure for a legal-looking config
    // (`[world_model] warmup` is schema-declared `0..=100`).
    assert!(
        warmup >= 1,
        "model_horizon_error needs warmup >= 1 (the frozen ablation holds the last OBSERVED step)"
    );
    let [batch, _, _] = observations.dims();

    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);

    let mut rolled = vec![0.0f32; horizon];
    let mut frozen = vec![0.0f32; horizon];
    // The model's reconstruction of the last observed state, held constant.
    let mut frozen_pred: Option<Tensor<2>> = None;

    let steps = warmup + horizon;
    for t in 0..steps {
        let z = if t < warmup {
            // observe: posterior latent (soft/expected)
            let feature = model
                .encoder
                .forward(slice_step(observations, t, config.obs_dim));
            let post_logits = model
                .posterior
                .forward(Tensor::cat(vec![h.clone(), feature], 1))
                .reshape([batch, config.groups, config.classes]);
            let z = soft_latent_unimix(post_logits, config.unimix);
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
            let z = soft_latent_unimix(prior_logits, config.unimix);
            let obs_hat = model
                .decoder
                .forward(Tensor::cat(vec![h.clone(), z.clone()], 1));
            let obs_t = slice_step(observations, t, config.obs_dim);
            rolled[t - warmup] = mse(obs_hat, obs_t.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("mse export")[0];
            let frozen_hat = frozen_pred
                .clone()
                .expect("frozen prediction captured during warmup");
            frozen[t - warmup] = mse(frozen_hat, obs_t)
                .into_data()
                .try_to_vec::<f32>()
                .expect("mse export")[0];
            z
        };

        if t + 1 < steps {
            // The diagnostic keeps the replay/action index unchanged: `a_t` is the action leaving
            // the state whose posterior/prior was read at step `t`, and advances the recursion to
            // `h_{t+1}`. Reward/continuation diagnostics, if added, must read this same `a_t`.
            let action_t = slice_step(actions, t, config.n_actions);
            let gru_in = Tensor::cat(vec![z, action_t], 1);
            h = model.gru.step(gru_in, h);
        }
    }
    (rolled, frozen)
}

#[cfg(all(test, feature = "flex"))]
mod mean_field_score_tests {
    use super::*;
    use burn::tensor::{TensorData, activation::softmax};

    fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn fitting_binary_mean_field_scorer_matches_reference_bits() {
        let device = Device::flex();
        let config = DynamicsConfig {
            hidden: 8,
            groups: 2,
            classes: 3,
            feature: 8,
            obs_dim: 4,
            ..Default::default()
        };
        device.seed(0xfeed_0123);
        let model = Dynamics::new(&config, &device);
        let mut hidden = Tensor::<2>::zeros([2, config.hidden], &device);
        for step in 0..3 {
            // This is the exact helper used by meanfield_fit's weighted scorer.
            let (latent, observation) = mean_field_score_step(&model, &config, hidden.clone());
            let logits =
                model
                    .prior
                    .forward(hidden.clone())
                    .reshape([2, config.groups, config.classes]);
            let reference_latent = softmax(logits, 2).reshape([2, config.latent_dim()]);
            let reference_observation = model.decoder.forward(Tensor::cat(
                vec![hidden.clone(), reference_latent.clone()],
                1,
            ));
            assert_eq!(bits(latent.clone()), bits(reference_latent.clone()));
            assert_eq!(bits(observation), bits(reference_observation));
            if step < 2 {
                let action =
                    Tensor::from_data(TensorData::new(vec![1.0, 0.0, 0.0, 1.0], [2, 2]), &device);
                hidden = model.gru.step(Tensor::cat(vec![latent, action], 1), hidden);
            }
        }
    }
}

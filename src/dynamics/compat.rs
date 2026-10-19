//! The latent dynamics model: a deterministic
//! GRU state `h` + a grouped-categorical stochastic latent `z` (prior predicts
//! `z` from `h`; posterior from `h` + the encoded observation), with decoder,
//! action-conditioned reward and continuation heads. Trained with teacher-forced reconstruction +
//! KL(posterior‖prior) + a free-running latent-overshoot term.
//!
//! START-STATE CONVENTION (`h_0 = 0`), crate-wide and load-bearing. Every recursion over the
//! dynamics model — the two training passes in [`run_sequence`], the teacher-forced pass alone
//! behind `Model::losses_with_features`, the [`model_horizon_error`] diagnostic, action selection,
//! the replay-prefix recursion that `world_model::sample_start_states` roots imagination with, and
//! the GPU-resident collectors — reads its first posterior at the zero recurrent state and only
//! then advances `h_{t+1} = GRU(z_t, a_t; h_t)`. Note what that does and does not say about
//! imagination since A rollout's root is a mid-episode state at recurrent depth
//! `min(t, imag_root_prefix)`, because rooting an arbitrary replay row at `h = 0` claimed a depth
//! the deployed policy never had there; the recursion that recovers it still starts at `h = 0`, at
//! the prefix's first row. The convention is about where a recursion begins, not where imagination
//! starts from. This crate uses the unprimed convention: resident collectors reset recurrent state
//! with a multiplicative mask (`h.mul(keep)`), which represents zero and no other initial state.

use burn::module::Module;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor, TensorData};

use crate::distributions::{
    continue_bce, kl_balanced_unimix, soft_latent_unimix, straight_through_unimix,
};
use crate::error::{ConfigError, ModelError};
use crate::internal::nn::{ConvEncoder, GruCell, LatentEncoder, Mlp};
use crate::twohot::{Twohot, TwohotError};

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
    /// Flattened stochastic latent width, `groups * classes`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::DimensionOverflow`] when the product does not fit `usize`.
    pub fn latent_dim(&self) -> Result<usize, ConfigError> {
        self.groups
            .checked_mul(self.classes)
            .ok_or(ConfigError::DimensionOverflow {
                field: "latent width",
            })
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
    ///
    /// # Errors
    ///
    /// Returns the codec's [`TwohotError`] when `reward_bins` and `reward_symlog_range` do not
    /// describe a representable grid.
    pub fn reward_twohot(&self) -> Result<Option<Twohot>, TwohotError> {
        (self.reward_bins >= 2)
            .then(|| Twohot::try_new(self.reward_bins, self.reward_symlog_range))
            .transpose()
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
    /// Construct every parameter from the backend's seeded initializers.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when `hidden`, `groups`, `classes`, `feature` or `obs_dim` is zero,
    /// a pixel shape's product is not `obs_dim`, a derived width or parameter count overflows, or
    /// the reward two-hot grid is unrepresentable; no parameter is created then. `n_actions` may
    /// be zero, which builds an action-free model.
    pub fn new(config: &DynamicsConfig, device: &Device) -> Result<Self, ConfigError> {
        let latent = Self::check(config)?;
        let h = config.hidden;
        Ok(Self {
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
        })
    }

    /// Validate every width the constructors derive from `config` before any parameter exists,
    /// returning the flattened latent width.
    fn check(config: &DynamicsConfig) -> Result<usize, ConfigError> {
        for (field, value) in [
            ("hidden", config.hidden),
            ("groups", config.groups),
            ("classes", config.classes),
            ("feature", config.feature),
            ("obs_dim", config.obs_dim),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid {
                    field,
                    reason: "must be nonzero",
                });
            }
        }
        let latent = config.latent_dim()?;
        let h = config.hidden;
        let width = |parts: &[usize], field: &'static str| {
            parts
                .iter()
                .try_fold(0usize, |total, part| total.checked_add(*part))
                .ok_or(ConfigError::DimensionOverflow { field })
        };
        let gru_input = width(&[latent, config.n_actions], "GRU input width")?;
        let posterior_input = width(&[h, config.feature], "posterior input width")?;
        let decoder_input = width(&[h, latent], "decoder input width")?;
        let head_input = width(&[h, latent, config.n_actions], "head input width")?;
        match config.pixel {
            Some((channels, height, width)) => {
                ConvEncoder::check(channels, height, width, config.feature)?;
                if channels
                    .checked_mul(height)
                    .and_then(|pixels| pixels.checked_mul(width))
                    != Some(config.obs_dim)
                {
                    return Err(ConfigError::Invalid {
                        field: "pixel",
                        reason: "channels * height * width must equal obs_dim",
                    });
                }
            }
            None => Mlp::check(config.obs_dim, config.feature, config.feature)?,
        }
        GruCell::check(gru_input, h)?;
        Mlp::check(h, h, latent)?;
        Mlp::check(posterior_input, h, latent)?;
        Mlp::check(decoder_input, h, config.obs_dim)?;
        Mlp::check(head_input, h, config.reward_out_dim())?;
        Mlp::check(head_input, h, 1)?;
        config.reward_twohot().map_err(|error| match error {
            TwohotError::InvalidBins => ConfigError::Invalid {
                field: "reward_bins",
                reason: "two-hot bin count must be between 2 and 2^24",
            },
            _ => ConfigError::Invalid {
                field: "reward_symlog_range",
                reason: "reward two-hot grid must be representable",
            },
        })?;
        Ok(latent)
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
    ) -> Result<Self, ConfigError> {
        validate_keyed_parameter_paths(config.pixel.is_some());
        let latent = Self::check(config)?;
        let h = config.hidden;
        Ok(Self {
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
        })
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

/// Shared weighted mean-field scorer step used by the fitting binary and parity tests: the
/// prior's expected latent at `hidden` (`[batch, config.hidden]`), flattened per group, and its
/// decoded observation. `config` must be the configuration `model` was built from.
///
/// # Errors
///
/// Returns [`ModelError::Shape`] when `hidden` is not `config.hidden` wide, checked from metadata
/// before any arithmetic.
pub fn mean_field_score_step(
    model: &Dynamics,
    config: &DynamicsConfig,
    hidden: Tensor<2>,
) -> Result<(Tensor<2>, Tensor<2>), ModelError> {
    let [batch, width] = hidden.dims();
    if width != config.hidden {
        return Err(ModelError::Shape {
            field: "hidden",
            expected: vec![batch, config.hidden],
            actual: vec![batch, width],
        });
    }
    let logits =
        model
            .prior
            .forward(hidden.clone())
            .reshape([batch, config.groups, config.classes]);
    let latent = flatten_latent(burn::tensor::activation::softmax(logits, 2));
    let observation = model
        .decoder
        .forward(Tensor::cat(vec![hidden, latent.clone()], 1));
    Ok((latent, observation))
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
    if valid_rows == 0 {
        return Err(ModelError::InvalidInput(
            "batch has no valid observation rows",
        ));
    }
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
        let z = flatten_latent(
            crate::distributions::sample_categorical(probs.clone(), draws)
                + (probs.clone() - probs.detach()),
        );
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

/// Flatten `[batch, groups, classes]` latents to `[batch, groups * classes]`; the product cannot
/// overflow because the tensor already holds that many elements per row.
fn flatten_latent(latent: Tensor<3>) -> Tensor<2> {
    let [batch, groups, classes] = latent.dims();
    latent.reshape([batch, groups * classes])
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
) -> Result<Tensor<1>, ModelError> {
    match codec {
        None => Ok(per_lane_mse(prediction, target)),
        Some(codec) => {
            let [batch, _] = prediction.dims();
            let bins = codec.bins();
            let targets = target
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|_| ModelError::TensorReadback("reward target"))?;
            let mut two_hot = vec![0.0f32; batch * bins];
            for (target, out) in targets.iter().zip(two_hot.chunks_exact_mut(bins)) {
                codec
                    .encode_into(*target, out)
                    .map_err(|error| match error {
                        TwohotError::NonFiniteTarget => {
                            ModelError::InvalidInput("legacy reward target must be finite")
                        }
                        _ => {
                            ModelError::InvalidInput("legacy reward target does not fit the codec")
                        }
                    })?;
            }
            let two_hot = Tensor::<2>::from_data(TensorData::new(two_hot, [batch, bins]), device);
            Ok((log_softmax(prediction, 1) * two_hot)
                .sum_dim(1)
                .neg()
                .reshape([batch]))
        }
    }
}

fn mask_col(mask: &Tensor<2>, t: usize) -> Tensor<1> {
    let [batch, _] = mask.dims();
    mask.clone().slice([0..batch, t..t + 1]).reshape([batch])
}

fn mask_sum(mask: Tensor<2>) -> Result<f32, ModelError> {
    Ok(scalar(mask.sum(), "sequence mask sum")?.max(1.0))
}

/// Reject sequence tensors whose shapes disagree with `config` or with each other.
///
/// Reads tensor metadata only, so it runs before any arithmetic, readback or random draw; the
/// observations fix the batch and step counts every other tensor must match.
fn check_sequence_shapes(
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    targets: Option<(&Tensor<3>, &Tensor<3>, &Tensor<2>)>,
    features: Option<&Tensor<3>>,
) -> Result<[usize; 2], ModelError> {
    let [batch, steps, _] = observations.dims();
    let expect = |field: &'static str, actual: &[usize], expected: Vec<usize>| {
        if actual == expected.as_slice() {
            Ok(())
        } else {
            Err(ModelError::Shape {
                field,
                expected,
                actual: actual.to_vec(),
            })
        }
    };
    expect(
        "observations",
        &observations.dims(),
        vec![batch, steps, config.obs_dim],
    )?;
    expect(
        "actions",
        &actions.dims(),
        vec![batch, steps, config.n_actions],
    )?;
    if let Some((rewards, continues, mask)) = targets {
        expect("rewards", &rewards.dims(), vec![batch, steps, 1])?;
        expect("continues", &continues.dims(), vec![batch, steps, 1])?;
        expect("mask", &mask.dims(), vec![batch, steps])?;
    }
    if let Some(features) = features {
        expect(
            "features",
            &features.dims(),
            vec![batch, steps, config.feature],
        )?;
    }
    Ok([batch, steps])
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
///
/// `uniform` supplies the posterior samples' uniform draws in `[0, 1)`: one call per batch row
/// and latent group at each teacher-forced step, in the row order of
/// [`straight_through_unimix`](crate::unstable::straight_through_unimix); the overshoot pass
/// draws nothing. A caller holding a `rand` generator passes `|| rng.random::<f32>()`, so this
/// API does not depend on the caller's `rand` version.
///
/// # Errors
///
/// Returns [`ModelError::Shape`] when a tensor disagrees with `config` or with the
/// observations' batch and step counts, checked from metadata before any draw;
/// [`ModelError::InvalidInput`] for a non-finite legacy reward target; and
/// [`ModelError::TensorReadback`] when a host readback fails.
#[allow(clippy::too_many_arguments)]
pub fn run_sequence(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>, // [batch, seq, OBS_DIM]
    actions: &Tensor<3>,      // [batch, seq, N_ACTIONS] one-hot
    rewards: &Tensor<3>,      // [batch, seq, 1]
    continues: &Tensor<3>,    // [batch, seq, 1] {0 = fall at this step, 1 = survive}
    mask: &Tensor<2>,         // [batch, seq] {0,1}
    overshoot_warmup: usize,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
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
        uniform,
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
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<SeqLosses, ModelError> {
    let [batch, seq_len] = check_sequence_shapes(
        config,
        observations,
        actions,
        Some((rewards, continues, mask)),
        features,
    )?;
    let latent = latent_width(config)?;
    let reward_codec = config
        .reward_twohot()
        .map_err(|_| ModelError::InvalidInput("reward two-hot grid is not representable"))?;

    // --- pass 1: teacher-forced (posterior) ---
    let mut heads = HeadLosses {
        rewards,
        continues,
        codec: reward_codec.as_ref(),
        reward: Tensor::<1>::zeros([1], device),
        continue_loss: Tensor::<1>::zeros([1], device),
    };
    let (recon, kl) = teacher_forced(
        model,
        config,
        observations,
        actions,
        mask,
        features,
        latent,
        Some(&mut heads),
        uniform,
        device,
    )?;

    let valid = mask_sum(mask.clone())?;
    let recon = recon.mul_scalar(1.0 / valid);
    let reward = heads.reward.mul_scalar(1.0 / valid);
    let kl = kl.mul_scalar(1.0 / valid);
    let continue_loss = heads.continue_loss.mul_scalar(1.0 / valid);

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
        mask_sum(mask.clone().slice([0..batch, overshoot_warmup..seq_len]))?
    } else {
        1.0
    };
    let open_loop = open_loop.mul_scalar(1.0 / predicted_valid);

    Ok(SeqLosses {
        recon,
        reward,
        kl,
        open_loop,
        continue_loss,
    })
}

/// Reconstruction and KL of the legacy sequence objective, valid-step normalised: the
/// teacher-forced pass of [`run_sequence`] without the reward and continuation heads, and
/// without the overshoot pass, which predicts nothing when its warmup covers every step.
///
/// Draws exactly as [`run_sequence`]: one `uniform` call per batch row and latent group at
/// every step, masked rows included, so the caller's random stream is unchanged. `valid` is the
/// mask's sum, at least 1, held by the caller on the host; a binary mask sums exactly in any
/// order, so it equals the device sum `run_sequence` reads back.
///
/// # Errors
///
/// Returns [`ModelError::Shape`] when a tensor disagrees with `config` or with the
/// observations' batch and step counts, checked from metadata before any draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sequence_reconstruction_kl(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    mask: &Tensor<2>,
    features: &Tensor<3>,
    valid: f32,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    let [batch, steps] =
        check_sequence_shapes(config, observations, actions, None, Some(features))?;
    if mask.dims() != [batch, steps] {
        return Err(ModelError::Shape {
            field: "mask",
            expected: vec![batch, steps],
            actual: mask.dims().to_vec(),
        });
    }
    let latent = latent_width(config)?;
    let (recon, kl) = teacher_forced(
        model,
        config,
        observations,
        actions,
        mask,
        Some(features),
        latent,
        None,
        uniform,
        device,
    )?;
    Ok((recon.mul_scalar(1.0 / valid), kl.mul_scalar(1.0 / valid)))
}

fn latent_width(config: &DynamicsConfig) -> Result<usize, ModelError> {
    config
        .latent_dim()
        .map_err(|_| ModelError::InvalidInput("latent width overflows"))
}

/// Reward and continuation targets of the teacher-forced pass, and their masked sums.
struct HeadLosses<'a> {
    rewards: &'a Tensor<3>,
    continues: &'a Tensor<3>,
    codec: Option<&'a Twohot>,
    reward: Tensor<1>,
    continue_loss: Tensor<1>,
}

/// The teacher-forced pass shared by [`run_sequence`] and [`sequence_reconstruction_kl`]:
/// posterior every step from `h_0 = 0`, one straight-through sample per step, and the GRU
/// advanced `steps - 1` times. Returns the masked reconstruction and KL sums; with `heads` it
/// also accumulates the reward and continuation losses there. Shapes are the caller's to check.
#[allow(clippy::too_many_arguments)]
fn teacher_forced(
    model: &Dynamics,
    config: &DynamicsConfig,
    observations: &Tensor<3>,
    actions: &Tensor<3>,
    mask: &Tensor<2>,
    features: Option<&Tensor<3>>,
    latent: usize,
    mut heads: Option<&mut HeadLosses<'_>>,
    mut uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    let [batch, seq_len, _] = observations.dims();
    // `h_0 = 0`: the first posterior is read at the ZERO recurrent state, matching every acting /
    // imagination recursion in the crate (see the module's start-state convention).
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    let mut recon = Tensor::<1>::zeros([1], device);
    let mut kl = Tensor::<1>::zeros([1], device);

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

        let z = straight_through_unimix(post_logits.clone(), &mut uniform, device, config.unimix)?
            .reshape([batch, latent]);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let action_t = slice_step(actions, t, config.n_actions);

        let obs_hat = model.decoder.forward(state.clone());
        let mask_t = mask_col(mask, t);
        recon = recon + (per_lane_mse(obs_hat, obs_t) * mask_t.clone()).sum();
        if let Some(heads) = heads.as_deref_mut() {
            let (reward_hat, continue_logit) = model.reward_continue(state, action_t.clone());
            let reward_t = slice_step(heads.rewards, t, 1);
            let continue_t = slice_step(heads.continues, t, 1);
            heads.reward = heads.reward.clone()
                + (reward_loss_per_lane(reward_hat, reward_t, heads.codec, device)?
                    * mask_t.clone())
                .sum();
            heads.continue_loss = heads.continue_loss.clone()
                + (continue_bce(continue_logit, continue_t, CONTINUE_POS_WEIGHT) * mask_t.clone())
                    .sum();
        }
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
    Ok((recon, kl))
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
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    if warmup == 0 {
        return Err(ModelError::InvalidInput(
            "model horizon warmup must be nonzero",
        ));
    }
    let [batch, seq_len] = check_sequence_shapes(config, observations, actions, None, None)?;
    let dims = observations.dims();
    let steps = warmup
        .checked_add(horizon)
        .filter(|steps| *steps <= seq_len)
        .ok_or_else(|| ModelError::Shape {
            field: "observations",
            expected: vec![batch, warmup.saturating_add(horizon), dims[2]],
            actual: dims.to_vec(),
        })?;

    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);

    let mut rolled = vec![0.0f32; horizon];
    let mut frozen = vec![0.0f32; horizon];
    // The model's reconstruction of the last observed state, held constant.
    let mut frozen_pred: Option<Tensor<2>> = None;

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
            let action_t = slice_step(actions, t, config.n_actions);
            let gru_in = Tensor::cat(vec![z, action_t], 1);
            h = model.gru.step(gru_in, h);
        }
    }
    Ok((rolled, frozen))
}

#[cfg(all(test, feature = "flex"))]
mod mean_field_score_tests {
    use super::*;
    use burn::tensor::{TensorData, activation::softmax};

    #[test]
    fn reconstruction_kl_rejects_zero_valid_rows_before_dividing() {
        let device = Device::flex();
        let config = DynamicsConfig {
            hidden: 4,
            groups: 1,
            classes: 2,
            feature: 4,
            ..Default::default()
        };
        let model = Dynamics::new(&config, &device).unwrap();
        let observations = Tensor::<3>::zeros([1, 2, config.obs_dim], &device);
        let actions = Tensor::<3>::zeros([1, 2, config.n_actions], &device);
        let mask = Tensor::<2>::zeros([1, 2], &device);
        let result = reconstruction_kl(
            &model,
            &config,
            &observations,
            &actions,
            &mask,
            &mask,
            None,
            super::super::noise::Noise::Compat,
            0,
            &device,
        );
        assert_eq!(
            result.err(),
            Some(ModelError::InvalidInput(
                "batch has no valid observation rows"
            ))
        );
    }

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
        let model = Dynamics::new(&config, &device).unwrap();
        let mut hidden = Tensor::<2>::zeros([2, config.hidden], &device);
        for step in 0..3 {
            // This is the exact helper used by meanfield_fit's weighted scorer.
            let (latent, observation) =
                mean_field_score_step(&model, &config, hidden.clone()).unwrap();
            let logits =
                model
                    .prior
                    .forward(hidden.clone())
                    .reshape([2, config.groups, config.classes]);
            let reference_latent = softmax(logits, 2).reshape([2, config.latent_dim().unwrap()]);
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

/// Fixed-input regression oracle for the legacy sequence losses. Each case feeds seeded `StdRng`
/// draws through the injected uniform closure and pins the exact draws consumed, the loss bits and,
/// with `training`, a digest of every parameter and input gradient. The expected reports were
/// recorded from the host-sampling, two-pass implementation before the device-sampling and
/// trimmed-core changes; a changed report is a behaviour change, never a tolerance question.
#[cfg(all(test, feature = "flex"))]
mod legacy_sampling_oracle {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use std::fmt::Write as _;

    pub(super) fn fnv(hash: &mut u64, word: u32) {
        for byte in word.to_le_bytes() {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub(super) fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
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
            super::super::noise::NoiseKey::new(0x5eed_0000 + case.seed),
            super::super::noise::StreamId::new(3),
        )
        .unwrap()
    }

    fn run(case: &Case, model: &Dynamics, inputs: &Inputs, recorder: &mut Recorder) -> SeqLosses {
        run_sequence_inner(
            model,
            &case.config,
            &inputs.observations,
            &inputs.actions,
            &inputs.rewards,
            &inputs.continues,
            &inputs.mask,
            inputs.features.as_ref(),
            case.warmup,
            || recorder.uniform(),
            &model.devices()[0],
        )
        .unwrap()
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
            write!(line, " {name}={:08x}", bits(value.clone())[0]).unwrap();
        }
        line
    }

    #[test]
    fn legacy_sequence_losses_and_draws_match_the_recorded_oracle() {
        let device = Device::flex();
        let mut report = String::new();
        for case in cases() {
            let model = model(&case, &device);
            let inputs = inputs(&case, &device, false);
            let mut recorder = Recorder::new(case.seed);
            let losses = run(&case, &model, &inputs, &mut recorder);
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
        assert_eq!(report, EXPECTED_SEQUENCE);
    }

    #[cfg(feature = "training")]
    #[test]
    fn legacy_sequence_gradients_match_the_recorded_oracle() {
        use burn::module::{ModuleVisitor, Param};

        struct Digest<'a> {
            grads: &'a burn::tensor::Gradients,
            hash: u64,
            params: usize,
        }
        impl ModuleVisitor for Digest<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.params += 1;
                match param.val().grad(self.grads) {
                    Some(grad) => bits(grad)
                        .into_iter()
                        .for_each(|word| fnv(&mut self.hash, word)),
                    None => fnv(&mut self.hash, u32::MAX),
                }
            }
        }

        let device = Device::flex().autodiff();
        let mut report = String::new();
        for case in cases() {
            let model = model(&case, &device);
            let inputs = inputs(&case, &device, true);
            let mut recorder = Recorder::new(case.seed);
            let losses = run(&case, &model, &inputs, &mut recorder);
            let line = loss_line(&losses);
            let total =
                losses.recon + losses.reward + losses.kl + losses.open_loop + losses.continue_loss;
            let grads = total.backward();
            let mut digest = Digest {
                grads: &grads,
                hash: 0xcbf2_9ce4_8422_2325,
                params: 0,
            };
            model.visit(&mut digest);
            for input in std::iter::once(&inputs.observations).chain(inputs.features.as_ref()) {
                let grad = input.grad(&grads).expect("input gradient");
                bits(grad)
                    .into_iter()
                    .for_each(|word| fnv(&mut digest.hash, word));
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
        assert_eq!(report, EXPECTED_GRADIENTS);
    }

    const EXPECTED_SEQUENCE: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafea open_loop=00000000 continue=3f4e87bb\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70\n";
    #[cfg(feature = "training")]
    const EXPECTED_GRADIENTS: &str = "\
t1 draws=4 digest=c246717a46338d66 recon=3e3010f2 reward=3e80b47a kl=3dccccce open_loop=00000000 continue=40daacc8 params=30 grads=32bfcaa13f9e1212\n\
t2-overshoot draws=8 digest=cbae49a6c5b0132c recon=3ef22db1 reward=3f9a1150 kl=3d815d02 open_loop=3f1aa48e continue=404ba266 params=30 grads=75739b096397b3da\n\
t2-masked-tail-unimix draws=8 digest=e7a8921ff7d5918e recon=3ef274bb reward=3f18ec51 kl=3dccccce open_loop=00000000 continue=3f6075f8 params=30 grads=92d67278b61f96ef\n\
t2-features-twohot draws=12 digest=3ce86855cb9d76e5 recon=3eff57f8 reward=3fd90d1f kl=3d5cafe8 open_loop=00000000 continue=3f4e87bb params=30 grads=681781f1a428e48e\n\
t3-singleton-classes draws=6 digest=72fe2ac00b4d3f5a recon=3eef5466 reward=3eb7ea77 kl=3dccccce open_loop=3f032522 continue=40400f70 params=30 grads=8d6478b5e5f0bf08\n";
}

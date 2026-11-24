//! The dynamics model network and the teacher-forced recursion every dynamics model objective
//! shares.
//!
//! [`Dynamics`] is the latent dynamics model: a deterministic GRU state
//! `h` plus a grouped-categorical stochastic latent `z` (the prior predicts `z` from `h`, the
//! posterior from `h` and the encoded observation), with a decoder and action-conditioned reward
//! and continuation heads. [`teacher_forced`] is the legacy-batch posterior pass, whose mask only
//! weights losses: the v1 model's sequence loss takes reconstruction and KL from it through
//! [`sequence_reconstruction_kl`], and `super::sequence_objective` adds the reward and
//! continuation heads per step and its overshoot pass. [`reconstruction_kl`] is the v1
//! transition objective, whose mask marks padding, with episode resets and device sampling. Both
//! run one step body, `teacher_pass`, under a `StepPolicy` that names each contract.
//!
//! START-STATE CONVENTION (`h_0 = 0`), crate-wide and load-bearing. Every recursion over the
//! dynamics model — the teacher-forced pass here, the legacy overshoot pass and
//! [`model_horizon_error`](crate::unstable::model_horizon_error) diagnostic, the v1 model's observe
//! and forecast paths, and Oniro's acting, imagination-root and resident-collector recursions that
//! migrate onto this crate — reads its first posterior at the zero recurrent state and only then
//! advances `h_{t+1} = GRU(z_t, a_t; h_t)`. The convention is about where a recursion begins, not
//! where imagination starts from: an imagination root is a mid-episode state at recurrent depth
//! `min(t, imag_root_prefix)`, and the recursion that recovers it still starts at `h = 0`, at the
//! prefix's first row. Resident collectors reset recurrent state with a multiplicative mask
//! (`h.mul(keep)`), which represents zero and no other initial state.

use std::collections::HashSet;

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use super::noise::{Noise, NoiseKey, NoisePurpose, StreamId};
use crate::config::ObservationPart;
use crate::distributions;
use crate::error::{ConfigError, ModelError};
use crate::internal::nn::{
    ConvEncoder, GruCell, LatentEncoder, MixedComponentDescriptor, MixedEncoder, Mlp,
};
use crate::twohot::{Twohot, TwohotError};

/// Unvalidated hyperparameters of the [`Dynamics`] network and its loss passes.
///
/// [`Dynamics::new`] checks the widths it builds from; the loss coefficients are not validated
/// here. The stable API derives this from a resolved configuration and an `Objective`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DynamicsConfig {
    /// Width of the GRU state `h` and of the hidden layer of every MLP but the encoder.
    pub hidden: usize,
    /// Number of categorical variables in the latent `z`; latent logits are shaped
    /// `[batch, groups, classes]`.
    pub groups: usize,
    /// Classes per latent categorical.
    pub classes: usize,
    /// Encoder output width, concatenated with `h` as the posterior input.
    pub feature: usize,
    /// Free-bits floor applied to the KL SUMMED over groups (a single budget for
    /// the whole latent — not per group).
    pub free_bits: f64,
    /// Weight of the dynamics KL term (posterior detached, training the prior); the
    /// representation term gets `1 - kl_balance`. Expected in `[0, 1]`.
    pub kl_balance: f64,
    /// Weight of the KL term in a combined loss. The dynamics model loss passes return the
    /// unweighted KL, so the caller applies it.
    pub kl_scale: f64,
    /// Observation / action dimensionality. These are ENV-derived runtime shapes
    /// (set from the env spec by the trainer, not hand-tuned); the defaults match
    /// `CartPole` (4 / 2), so `DynamicsConfig::default()` followed by field assignment stays
    /// convenient.
    pub obs_dim: usize,
    /// Action width; `0` builds an action-free model whose action tensors have no columns.
    pub n_actions: usize,
    /// `Some((C, H, W))` uses a Conv2d encoder over a flat stacked-image observation
    /// (`obs_dim == C*H*W`); `None` (the default) uses the MLP vector encoder. The
    /// decoder still reconstructs the flat `obs_dim` either way.
    pub pixel: Option<(usize, usize, usize)>,
    /// `Some(parts)` uses a mixed encoder over a packed observation whose parts' widths sum to
    /// `obs_dim`: one branch per part, fused to `feature` (see [`ObservationPart`]). Exclusive
    /// with `pixel`; `None` (the default) leaves the encoder to `pixel`.
    pub mixed: Option<Vec<ObservationPart>>,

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
            mixed: None,
            unimix: 0.0,
            reward_bins: 0,
            reward_symlog_range: 6.0,
        }
    }
}

struct CheckedWidths {
    latent: usize,
    gru_input: usize,
    posterior_input: usize,
    decoder_input: usize,
    head_input: usize,
}

impl CheckedWidths {
    fn new(config: &DynamicsConfig) -> Result<Self, ConfigError> {
        let latent = config.latent_dim()?;
        let gru_input = checked_width(latent, config.n_actions, "GRU input width")?;
        let posterior_input =
            checked_width(config.hidden, config.feature, "posterior input width")?;
        let decoder_input = checked_width(config.hidden, latent, "decoder input width")?;
        let head_input = checked_width(decoder_input, config.n_actions, "head input width")?;
        Ok(Self {
            latent,
            gru_input,
            posterior_input,
            decoder_input,
            head_input,
        })
    }
}

fn checked_width(left: usize, right: usize, field: &'static str) -> Result<usize, ConfigError> {
    left.checked_add(right)
        .ok_or(ConfigError::DimensionOverflow { field })
}

impl DynamicsConfig {
    pub(super) fn check_positive_dimensions(
        &self,
        reason: &'static str,
    ) -> Result<(), ConfigError> {
        for (field, value) in [
            ("hidden", self.hidden),
            ("groups", self.groups),
            ("classes", self.classes),
            ("feature", self.feature),
            ("obs_dim", self.obs_dim),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid { field, reason });
            }
        }
        Ok(())
    }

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
    /// `#[derive(Module)]` [`Dynamics`]. The sequence objective
    /// ([`run_sequence`](crate::unstable::run_sequence)) uses it to encode reward targets for the
    /// categorical head, and config resolution uses it to reject unrepresentable grids. The scalar
    /// head uses no codec.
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
    /// Encodes a flat `[batch, obs_dim]` observation to `[batch, feature]`: a vector MLP, or a
    /// convolutional or mixed encoder when `pixel` or `mixed` is configured.
    pub encoder: LatentEncoder,
    /// Advances `h_{t+1} = GRU([z_t, a_t]; h_t)`.
    pub gru: GruCell,
    /// Predicts `[batch, groups * classes]` latent logits from `h` alone.
    pub prior: Mlp,
    /// Predicts `[batch, groups * classes]` latent logits from `[h, feature]`.
    pub posterior: Mlp,
    /// Reconstructs the flat `[batch, obs_dim]` observation from `[h, z]`.
    pub decoder: Mlp,
    /// Predicts reward from the current latent state and the action leaving it: `[h, z, a]`.
    pub reward: Mlp,
    /// Predicts P(continue) = sigmoid(logit) from `[h, z, a]` — the
    /// action-conditioned termination signal that carries `CartPole`'s control reward.
    pub continue_head: Mlp,
}

impl Dynamics {
    /// Construct every parameter from the backend's seeded initializers.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when `hidden`, `groups`, `classes`, `feature` or `obs_dim` is zero,
    /// a pixel shape's product or the mixed parts' total width is not `obs_dim`, both `pixel` and
    /// `mixed` are set, a derived width or parameter count overflows, or the reward two-hot grid
    /// is unrepresentable; no parameter is created then. `n_actions` may be zero, which builds an
    /// action-free model.
    pub fn new(config: &DynamicsConfig, device: &Device) -> Result<Self, ConfigError> {
        let widths = Self::check(config)?;
        let h = config.hidden;
        Ok(Self {
            encoder: match (config.pixel, &config.mixed) {
                (_, Some(parts)) => LatentEncoder::Mixed(MixedEncoder::new(
                    &MixedComponentDescriptor::packed(parts),
                    config.feature,
                    config.feature,
                    device,
                )),
                (Some((c, h, w)), None) => {
                    LatentEncoder::Pixel(ConvEncoder::new(c, h, w, config.feature, device))
                }
                (None, None) => LatentEncoder::Vector(Mlp::new(
                    config.obs_dim,
                    config.feature,
                    config.feature,
                    device,
                )),
            },
            gru: GruCell::new(widths.gru_input, h, device),
            prior: Mlp::new(h, h, widths.latent, device),
            posterior: Mlp::new(widths.posterior_input, h, widths.latent, device),
            decoder: Mlp::new(widths.decoder_input, h, config.obs_dim, device),
            // Reward and continuation are paired with the current replay tuple `(s_t, a_t, r_t,
            // c_t)`, so their input includes the action executed from the current latent state.
            reward: Mlp::new(widths.head_input, h, config.reward_out_dim(), device),
            continue_head: Mlp::new(widths.head_input, h, 1, device),
        })
    }

    /// Validate the raw constructor configuration before any parameter exists.
    fn check(config: &DynamicsConfig) -> Result<CheckedWidths, ConfigError> {
        config.check_positive_dimensions("must be nonzero")?;
        let widths = CheckedWidths::new(config)?;
        check_encoder(config)?;
        check_model_layers(config, &widths)?;
        check_reward_grid(config)?;
        Ok(widths)
    }

    /// Construct every parameter from host-generated path-indexed keyed values. Parameter paths and
    /// flat tensor indices, not construction order, identify draws. The version 1 path set is
    /// `encoder.vector.fc1/fc2`, pixel `encoder.conv1/conv2/head`, or mixed
    /// `encoder.mixed.{i}.state.fc1/fc2` and `encoder.mixed.{i}.pixels.conv1/conv2/head` per part
    /// `i` plus `encoder.mixed.fuse`, followed by `gru.update/reset/candidate`, `prior`,
    /// `posterior`, `decoder`, `reward`, and `continue_head`; every MLP has `fc1` and `fc2`, each
    /// with `weight` and `bias`. Tensor elements use their row-major flat index. Renaming a path
    /// intentionally changes its stream.
    pub(crate) fn new_keyed(
        config: &DynamicsConfig,
        device: &Device,
        key: NoiseKey,
        stream: StreamId,
    ) -> Result<Self, ConfigError> {
        let widths = Self::check(config)?;
        validate_keyed_parameter_paths(KeyedEncoder::of(config));
        let h = config.hidden;
        Ok(Self {
            encoder: match (config.pixel, &config.mixed) {
                (_, Some(parts)) => LatentEncoder::Mixed(MixedEncoder::new_keyed(
                    &MixedComponentDescriptor::packed(parts),
                    config.feature,
                    config.feature,
                    device,
                    key,
                    stream,
                    "encoder.mixed",
                    ["state", "pixels"],
                )),
                (Some((channels, height, width)), None) => {
                    LatentEncoder::Pixel(ConvEncoder::new_keyed(
                        channels,
                        height,
                        width,
                        config.feature,
                        device,
                        key,
                        stream,
                        "encoder",
                    ))
                }
                (None, None) => LatentEncoder::Vector(Mlp::new_keyed(
                    config.obs_dim,
                    config.feature,
                    config.feature,
                    device,
                    key,
                    stream,
                    "encoder.vector",
                )),
            },
            gru: GruCell::new_keyed(widths.gru_input, h, device, key, stream),
            prior: Mlp::new_keyed(h, h, widths.latent, device, key, stream, "prior"),
            posterior: Mlp::new_keyed(
                widths.posterior_input,
                h,
                widths.latent,
                device,
                key,
                stream,
                "posterior",
            ),
            decoder: Mlp::new_keyed(
                widths.decoder_input,
                h,
                config.obs_dim,
                device,
                key,
                stream,
                "decoder",
            ),
            reward: Mlp::new_keyed(
                widths.head_input,
                h,
                config.reward_out_dim(),
                device,
                key,
                stream,
                "reward",
            ),
            continue_head: Mlp::new_keyed(
                widths.head_input,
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
        let state_action = append_action(state, action);
        (
            self.reward.forward(state_action.clone()),
            self.continue_head.forward(state_action),
        )
    }
}

fn check_encoder(config: &DynamicsConfig) -> Result<(), ConfigError> {
    match (config.pixel, &config.mixed) {
        (Some(_), Some(_)) => Err(ConfigError::Invalid {
            field: "mixed",
            reason: "cannot be combined with pixel",
        }),
        (None, Some(parts)) => {
            MixedComponentDescriptor::check_parts(parts, config.obs_dim)?;
            MixedEncoder::check(
                &MixedComponentDescriptor::packed(parts),
                config.obs_dim,
                config.feature,
                config.feature,
            )?;
            Ok(())
        }
        (Some((channels, height, width)), None) => {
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
            Ok(())
        }
        (None, None) => Mlp::check(config.obs_dim, config.feature, config.feature),
    }
}

fn check_model_layers(config: &DynamicsConfig, widths: &CheckedWidths) -> Result<(), ConfigError> {
    let hidden = config.hidden;
    GruCell::check(widths.gru_input, hidden)?;
    Mlp::check(hidden, hidden, widths.latent)?;
    Mlp::check(widths.posterior_input, hidden, widths.latent)?;
    Mlp::check(widths.decoder_input, hidden, config.obs_dim)?;
    Mlp::check(widths.head_input, hidden, config.reward_out_dim())?;
    Mlp::check(widths.head_input, hidden, 1)
}

fn check_reward_grid(config: &DynamicsConfig) -> Result<(), ConfigError> {
    config
        .reward_twohot()
        .map_err(|error| match error {
            TwohotError::InvalidBins => ConfigError::Invalid {
                field: "reward_bins",
                reason: "two-hot bin count must be between 2 and 2^24",
            },
            _ => ConfigError::Invalid {
                field: "reward_symlog_range",
                reason: "reward two-hot grid must be representable",
            },
        })
        .map(|_| ())
}

/// Append action columns to a state vector. Action-free models use an empty action tensor to
/// preserve the public shape contract; omitting those columns avoids empty-width tensor kernels.
pub(crate) fn append_action(state: Tensor<2>, action: Tensor<2>) -> Tensor<2> {
    if action.dims()[1] == 0 {
        state
    } else {
        Tensor::cat(vec![state, action], 1)
    }
}

/// The encoder layout whose keyed parameter paths a configuration selects.
#[derive(Clone, Copy)]
enum KeyedEncoder<'a> {
    Vector,
    Pixel,
    Mixed(&'a [ObservationPart]),
}

impl<'a> KeyedEncoder<'a> {
    fn of(config: &'a DynamicsConfig) -> Self {
        match (config.pixel, &config.mixed) {
            (_, Some(parts)) => Self::Mixed(parts),
            (Some(_), None) => Self::Pixel,
            (None, None) => Self::Vector,
        }
    }
}

fn keyed_parameter_paths(encoder: KeyedEncoder<'_>) -> Vec<String> {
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

    fn conv_encoder(paths: &mut Vec<String>, prefix: &str) {
        conv(paths, &format!("{prefix}.conv1"));
        conv(paths, &format!("{prefix}.conv2"));
        linear(paths, &format!("{prefix}.head"));
    }

    let mut paths = Vec::new();
    match encoder {
        KeyedEncoder::Vector => mlp(&mut paths, "encoder.vector"),
        KeyedEncoder::Pixel => conv_encoder(&mut paths, "encoder"),
        KeyedEncoder::Mixed(parts) => {
            for (index, part) in parts.iter().enumerate() {
                match part {
                    ObservationPart::State { .. } => {
                        mlp(&mut paths, &format!("encoder.mixed.{index}.state"));
                    }
                    ObservationPart::Pixels { .. } => {
                        conv_encoder(&mut paths, &format!("encoder.mixed.{index}.pixels"));
                    }
                }
            }
            linear(&mut paths, "encoder.mixed.fuse");
        }
    }
    for prefix in ["gru.update", "gru.reset", "gru.candidate"] {
        linear(&mut paths, prefix);
    }
    for prefix in ["prior", "posterior", "decoder", "reward", "continue_head"] {
        mlp(&mut paths, prefix);
    }
    paths
}

fn validate_keyed_parameter_paths(encoder: KeyedEncoder<'_>) {
    let paths = keyed_parameter_paths(encoder);
    let unique: HashSet<_> = paths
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
    use std::collections::{BTreeMap, HashSet};

    use super::super::noise::{NoiseKey, StreamId};
    use super::*;

    #[test]
    fn documented_vector_pixel_and_mixed_path_sets_are_distinct_and_order_independent() {
        let vector = keyed_parameter_paths(KeyedEncoder::Vector);
        let pixel = keyed_parameter_paths(KeyedEncoder::Pixel);
        let mixed = keyed_parameter_paths(KeyedEncoder::Mixed(&[
            ObservationPart::State { dim: 4 },
            ObservationPart::Pixels {
                channels: 3,
                height: 8,
                width: 8,
            },
        ]));
        for paths in [&vector, &pixel, &mixed] {
            let unique: HashSet<_> = paths
                .iter()
                .map(|path| super::super::noise::parameter_path_id(path))
                .collect();
            assert_eq!(unique.len(), paths.len());
        }
        assert_eq!(vector.len(), 30);
        assert_eq!(pixel.len(), 32);
        assert_eq!(mixed.len(), 38);
        assert!(mixed.contains(&"encoder.mixed.1.pixels.head.weight".to_owned()));
        assert!(mixed.contains(&"encoder.mixed.fuse.bias".to_owned()));

        let key = NoiseKey::new(101);
        let stream = StreamId::new(0x494e_4954);
        for paths in [&vector, &pixel, &mixed] {
            let forward: BTreeMap<_, _> = paths
                .iter()
                .map(|path| {
                    let values = (0..8)
                        .map(|index| {
                            crate::internal::random::parameter_uniform(
                                key,
                                stream,
                                super::super::noise::parameter_path_id(path),
                                index,
                                -1.0,
                                1.0,
                            )
                            .to_bits()
                        })
                        .collect::<Vec<_>>();
                    (path.clone(), values)
                })
                .collect();
            let reverse: BTreeMap<_, _> = paths
                .iter()
                .rev()
                .map(|path| {
                    let values = (0..8)
                        .map(|index| {
                            crate::internal::random::parameter_uniform(
                                key,
                                stream,
                                super::super::noise::parameter_path_id(path),
                                index,
                                -1.0,
                                1.0,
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

/// The `[batch, steps, ·]` tensors one teacher-forced pass reads, on one device.
#[derive(Clone, Copy)]
pub(crate) struct StepInputs<'a> {
    /// `[batch, steps, obs_dim]`.
    pub(crate) observations: &'a Tensor<3>,
    /// `[batch, steps, n_actions]`.
    pub(crate) actions: &'a Tensor<3>,
    /// `[batch, steps]` loss weights.
    pub(crate) mask: &'a Tensor<2>,
    /// `[batch, steps, feature]` encoded observations, or `None` to encode each step's
    /// observation inside the loop, where the encoder gradients then accumulate step by step.
    pub(crate) features: Option<&'a Tensor<3>>,
}

/// What one teacher-forced step shows a caller's extra heads.
pub(crate) struct TeacherStep {
    /// Step index.
    pub(crate) t: usize,
    /// `[h_t, z_t]`, the latent state the decoder read.
    pub(crate) state: Tensor<2>,
    /// `a_t`, the action leaving that state.
    pub(crate) action: Tensor<2>,
    /// The step's mask column, `[batch]`.
    pub(crate) mask: Tensor<1>,
}

/// The mask contract and draw source of one teacher-forced pass. [`teacher_pass`] runs the step
/// body both contracts share (prior, posterior, straight-through sample, decoder, masked
/// reconstruction and KL); a variant fixes where they differ: resets, the feature row the
/// posterior reads, the source of the sample's uniforms, and the recurrent update. Both start
/// from `h_0 = 0` and apply the GRU `steps - 1` times. Each variant keeps the operation order,
/// and so the float association and draw order, that its recorded oracles pin.
enum StepPolicy<'a> {
    /// Legacy contract ([`teacher_forced`]): the mask is a loss weight, not padding. Nothing resets
    /// the state, so callers must supply single-episode windows; every row, masked or not, feeds
    /// its caller feature to the posterior, samples through
    /// [`distributions::straight_through_unimix`] with one `uniform` call per batch row and latent
    /// group, and advances the GRU. `latent` is the checked `groups * classes`.
    LossWeight {
        uniform: &'a mut dyn FnMut() -> f32,
        latent: usize,
    },
    /// Padding contract ([`reconstruction_kl`]): the mask marks valid rows. The state is zeroed
    /// before each valid row marked in `reset_before_current`; an invalid row's feature is
    /// multiplied by zero, so a caller holding non-finite padding selects it away first, and its
    /// state is carried over unchanged. The sample draws `draw_count` device uniforms from
    /// `noise` at each step, addressed by the step index.
    Padding {
        reset_before_current: &'a Tensor<2>,
        noise: Noise,
        draw_count: usize,
    },
}

/// The teacher-forced pass shared by `sequence_objective::run_sequence` and
/// [`sequence_reconstruction_kl`]: posterior every step from `h_0 = 0`, one straight-through
/// sample per step, and the GRU advanced `steps - 1` times, every row included; the mask weights
/// the losses only (see [`StepPolicy::LossWeight`]). Returns the masked reconstruction and KL
/// sums. After each step's reconstruction and before its KL, `on_step` sees the step's state,
/// action and mask, so a caller can add heads without a second pass; the core itself passes
/// `|_| Ok(())`. `latent` is the checked `groups * classes`; shapes are the caller's to check.
pub(crate) fn teacher_forced(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: StepInputs<'_>,
    latent: usize,
    mut uniform: impl FnMut() -> f32,
    device: &Device,
    on_step: impl FnMut(TeacherStep) -> Result<(), ModelError>,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    teacher_pass(
        model,
        config,
        inputs,
        StepPolicy::LossWeight {
            uniform: &mut uniform,
            latent,
        },
        device,
        on_step,
    )
}

/// Step `t`'s encoder feature: a slice of precomputed `features`, or the encoder applied to
/// `obs_t` here, inside the step, so its gradient accumulates in step order. Padding zeroes an
/// invalid row's feature (see [`StepPolicy::Padding`]).
fn step_feature(
    model: &Dynamics,
    features: Option<&Tensor<3>>,
    obs_t: &Tensor<2>,
    policy: &StepPolicy<'_>,
    mask_t: &Tensor<1>,
    t: usize,
) -> Tensor<2> {
    let feature = match features {
        Some(features) => slice_step(features, t, features.dims()[2]),
        None => model.encoder.forward(obs_t.clone()),
    };
    match policy {
        StepPolicy::LossWeight { .. } => feature,
        StepPolicy::Padding { .. } => {
            let [batch, _] = feature.dims();
            feature * mask_t.clone().reshape([batch, 1])
        }
    }
}

/// Step `t`'s flattened latent sample from its posterior logits under `policy`.
fn step_latent(
    policy: &mut StepPolicy<'_>,
    post_logits: Tensor<3>,
    t: usize,
    config: &DynamicsConfig,
    device: &Device,
) -> Result<Tensor<2>, ModelError> {
    let [batch, _, _] = post_logits.dims();
    Ok(match policy {
        StepPolicy::LossWeight { uniform, latent } => distributions::straight_through_unimix(
            post_logits,
            &mut **uniform,
            device,
            config.unimix,
        )?
        .reshape([batch, *latent]),
        StepPolicy::Padding {
            noise, draw_count, ..
        } => {
            let probs = distributions::categorical_probs(post_logits, config.unimix);
            let step = u64::try_from(t).map_err(|_| ModelError::Limit {
                what: "dynamics model categorical draw step",
            })?;
            let draws = super::noise::inference_uniforms(
                *noise,
                *draw_count,
                step,
                0,
                NoisePurpose::Observe,
                device,
            );
            distributions::flatten_latent(
                distributions::sample_categorical(probs.clone(), draws)
                    + (probs.clone() - probs.detach()),
            )
        }
    })
}

/// One teacher-forced pass under `policy`; returns the mask-weighted reconstruction and KL sums.
/// `on_step` runs after each step's reconstruction and before its KL.
fn teacher_pass(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: StepInputs<'_>,
    mut policy: StepPolicy<'_>,
    device: &Device,
    mut on_step: impl FnMut(TeacherStep) -> Result<(), ModelError>,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    let StepInputs {
        observations,
        actions,
        mask,
        features,
    } = inputs;
    let [batch, steps, _] = observations.dims();
    // `h_0 = 0`: the first posterior is read at the ZERO recurrent state, matching every acting /
    // imagination recursion in the crate (see the module's start-state convention).
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    let mut recon = Tensor::<1>::zeros([1], device);
    let mut kl = Tensor::<1>::zeros([1], device);

    for t in 0..steps {
        let mask_t = mask_col(mask, t);
        if let StepPolicy::Padding {
            reset_before_current,
            ..
        } = policy
        {
            let reset = mask_col(reset_before_current, t) * mask_t.clone();
            let reset = reset.reshape([batch, 1]);
            h = h.mul(reset.neg().add_scalar(1.0));
        }
        let obs_t = slice_step(observations, t, config.obs_dim);
        let feature = step_feature(model, features, &obs_t, &policy, &mask_t, t);

        let prior_logits =
            model
                .prior
                .forward(h.clone())
                .reshape([batch, config.groups, config.classes]);
        let post_logits = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([batch, config.groups, config.classes]);

        let z = step_latent(&mut policy, post_logits.clone(), t, config, device)?;
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let action_t = slice_step(actions, t, config.n_actions);

        let obs_hat = model.decoder.forward(state.clone());
        recon = recon + (per_lane_mse(obs_hat, obs_t) * mask_t.clone()).sum();
        on_step(TeacherStep {
            t,
            state,
            action: action_t.clone(),
            mask: mask_t.clone(),
        })?;
        kl = kl
            + (distributions::kl_balanced_unimix(
                post_logits,
                prior_logits,
                config.free_bits,
                config.kl_balance,
                config.unimix,
            ) * mask_t.clone())
            .sum();

        // Advance to `h_{t+1} = GRU(z_t, a_t; h_t)` for the NEXT step's posterior. Skipped on the
        // final step, which has no reader — the pass applies the GRU exactly `steps - 1` times.
        if t + 1 < steps {
            let gru_in = append_action(z, action_t);
            h = match policy {
                StepPolicy::LossWeight { .. } => model.gru.step(gru_in, h),
                // An invalid row keeps `h_t`.
                StepPolicy::Padding { .. } => {
                    let next_h = model.gru.step(gru_in, h.clone());
                    let active = mask_t.reshape([batch, 1]);
                    next_h.mul(active.clone()) + h.mul(active.neg().add_scalar(1.0))
                }
            };
        }
    }
    Ok((recon, kl))
}

/// Reconstruction and KL of the legacy sequence objective, valid-step normalised: the
/// teacher-forced pass of `sequence_objective::run_sequence` without the reward and continuation
/// heads, and without the overshoot pass, which predicts nothing when its warmup covers every
/// step.
///
/// Draws exactly as `sequence_objective::run_sequence`: one `uniform` call per batch row and
/// latent group at every step, masked rows included, so the caller's random stream is unchanged.
/// `valid` is the mask's sum, at least 1, held by the caller on the host; a binary mask sums
/// exactly in any order, so it equals the device sum the sequence objective reads back. This uses
/// the legacy loss-weight recurrence, which carries state through every row; callers must provide
/// single-episode windows.
///
/// # Errors
///
/// Returns [`ModelError::Shape`] when a tensor disagrees with `config` or with the
/// observations' batch and step counts, checked from metadata before any draw.
pub(crate) fn sequence_reconstruction_kl(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: StepInputs<'_>,
    valid: f32,
    uniform: impl FnMut() -> f32,
    device: &Device,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    let [batch, steps] = check_sequence_shapes(
        config,
        inputs.observations,
        inputs.actions,
        None,
        inputs.features,
    )?;
    if inputs.mask.dims() != [batch, steps] {
        return Err(ModelError::Shape {
            field: "mask",
            expected: vec![batch, steps],
            actual: inputs.mask.dims().to_vec(),
        });
    }
    let latent = latent_width(config)?;
    let (recon, kl) = teacher_forced(model, config, inputs, latent, uniform, device, |_| Ok(()))?;
    Ok((recon.mul_scalar(1.0 / valid), kl.mul_scalar(1.0 / valid)))
}

/// V1 standalone objective over prepared transitions: current-observation reconstruction plus
/// balanced KL, with keyed or compatibility device sampling. This stays separate from the legacy
/// learner's reward, continuation, and prior-overshooting terms. `reset_before_current`
/// (`[batch, steps]`) zeroes the recurrent state before each valid row that starts an episode;
/// invalid rows neither read features nor advance the state (see [`StepPolicy::Padding`]).
pub(crate) fn reconstruction_kl(
    model: &Dynamics,
    config: &DynamicsConfig,
    inputs: StepInputs<'_>,
    reset_before_current: &Tensor<2>,
    noise: Noise,
    valid_rows: usize,
    device: &Device,
) -> Result<(Tensor<1>, Tensor<1>), ModelError> {
    if valid_rows == 0 {
        return Err(ModelError::InvalidInput(
            "batch has no valid observation rows",
        ));
    }
    let [batch, _, _] = inputs.observations.dims();
    let draw_count = batch.checked_mul(config.groups).ok_or(ModelError::Limit {
        what: "dynamics model categorical draws",
    })?;
    let (reconstruction, kl) = teacher_pass(
        model,
        config,
        inputs,
        StepPolicy::Padding {
            reset_before_current,
            noise,
            draw_count,
        },
        device,
        |_| Ok(()),
    )?;

    let valid_count = valid_rows as f32;
    Ok((
        reconstruction.mul_scalar(1.0 / valid_count),
        kl.mul_scalar(1.0 / valid_count),
    ))
}

/// The checked `groups * classes` latent width of a sequence call.
pub(crate) fn latent_width(config: &DynamicsConfig) -> Result<usize, ModelError> {
    config
        .latent_dim()
        .map_err(|_| ModelError::InvalidInput("latent width overflows"))
}

/// Encode a `[batch, steps, obs]` sequence in one encoder pass over `[batch * steps, obs]` rows:
/// `[batch, steps, feature]`. The encoder maps each row on its own, so this equals encoding step
/// by step and concatenating.
pub(crate) fn encode_steps(model: &Dynamics, observations: Tensor<3>) -> Tensor<3> {
    let [batch, steps, obs] = observations.dims();
    let encoded = model
        .encoder
        .forward(observations.reshape([batch * steps, obs]));
    let feature = encoded.dims()[1];
    encoded.reshape([batch, steps, feature])
}

pub(crate) fn slice_step(seq: &Tensor<3>, t: usize, width: usize) -> Tensor<2> {
    let [batch, _, _] = seq.dims();
    seq.clone()
        .slice([0..batch, t..t + 1, 0..width])
        .squeeze_dim::<2>(1)
}

/// Per-lane mean over the feature dim -> `[batch]` (the per-step, per-lane MSE).
pub(crate) fn per_lane_mse(prediction: Tensor<2>, target: Tensor<2>) -> Tensor<1> {
    let [batch, _] = prediction.dims();
    (prediction - target)
        .powf_scalar(2.0)
        .mean_dim(1)
        .reshape([batch])
}

pub(crate) fn mask_col(mask: &Tensor<2>, t: usize) -> Tensor<1> {
    let [batch, _] = mask.dims();
    mask.clone().slice([0..batch, t..t + 1]).reshape([batch])
}

/// Reject sequence tensors whose shapes disagree with `config` or with each other.
///
/// Reads tensor metadata only, so it runs before any arithmetic, readback or random draw; the
/// observations fix the batch and step counts every other tensor must match.
pub(crate) fn check_sequence_shapes(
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

#[cfg(all(test, feature = "flex"))]
mod reconstruction_tests {
    use super::super::noise::{Noise, NoiseKey, StreamId};
    use super::*;

    /// Both policies run one step body; each keeps its mask contract. A masked middle row's
    /// features reach the next valid row through the recurrence under the loss-weight policy,
    /// and are neither read nor carried under the padding policy.
    #[test]
    fn step_policies_keep_their_mask_contracts() {
        use burn::tensor::TensorData;
        let device = Device::flex();
        let config = DynamicsConfig {
            hidden: 6,
            groups: 2,
            classes: 3,
            feature: 5,
            ..Default::default()
        };
        let model =
            Dynamics::new_keyed(&config, &device, NoiseKey::new(41), StreamId::new(0)).unwrap();
        let tensor3 = |values: Vec<f32>, shape: [usize; 3]| {
            Tensor::<3>::from_data(TensorData::new(values, shape), &device)
        };
        let observations = tensor3(
            (0..12).map(|i| (i as f32 * 0.37).sin()).collect(),
            [1, 3, 4],
        );
        let actions = tensor3(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0], [1, 3, 2]);
        let mask = Tensor::<2>::from_data(TensorData::new(vec![1.0, 0.0, 1.0], [1, 3]), &device);
        let no_reset = Tensor::<2>::zeros([1, 3], &device);
        let features = |delta: f32| {
            tensor3(
                (0..15)
                    .map(|i| (i as f32 * 0.29).cos() + if i / 5 == 1 { delta } else { 0.0 })
                    .collect(),
                [1, 3, 5],
            )
        };
        let bits = |(recon, kl): (Tensor<1>, Tensor<1>)| {
            [recon, kl].map(|loss| loss.into_data().try_to_vec::<f32>().unwrap()[0].to_bits())
        };
        let loss_weight = |delta: f32| {
            let features = features(delta);
            let inputs = StepInputs {
                observations: &observations,
                actions: &actions,
                mask: &mask,
                features: Some(&features),
            };
            bits(sequence_reconstruction_kl(&model, &config, inputs, 2.0, || 0.5, &device).unwrap())
        };
        let padding = |delta: f32| {
            let features = features(delta);
            let inputs = StepInputs {
                observations: &observations,
                actions: &actions,
                mask: &mask,
                features: Some(&features),
            };
            let noise = Noise::Keyed {
                key: NoiseKey::new(42),
                stream: StreamId::new(1),
            };
            bits(reconstruction_kl(&model, &config, inputs, &no_reset, noise, 2, &device).unwrap())
        };
        assert_ne!(loss_weight(30.0), loss_weight(-30.0));
        assert_eq!(padding(30.0), padding(-30.0));
        assert_eq!(padding(30.0), padding(0.0));
    }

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
        let model =
            Dynamics::new_keyed(&config, &device, NoiseKey::new(0x0d), StreamId::new(0)).unwrap();
        let observations = Tensor::<3>::zeros([1, 2, config.obs_dim], &device);
        let actions = Tensor::<3>::zeros([1, 2, config.n_actions], &device);
        let mask = Tensor::<2>::zeros([1, 2], &device);
        let features = Tensor::<3>::zeros([1, 2, config.feature], &device);
        let result = reconstruction_kl(
            &model,
            &config,
            StepInputs {
                observations: &observations,
                actions: &actions,
                mask: &mask,
                features: Some(&features),
            },
            &mask,
            Noise::Compat,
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
}

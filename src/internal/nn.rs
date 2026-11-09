use crate::config::ObservationPart;
use crate::error::{ConfigError, ModelError};
use burn::module::Module;
use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation;
use burn::tensor::{Device, Tensor};

/// Two-layer MLP head (`ReLU` hidden).
#[derive(Module, Debug)]
pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    /// Fallible compatibility constructor for downstream composition.
    ///
    /// Validates dimensions and the complete F32 parameter allocation size before
    /// creating any Burn parameters. This representability check is not a resource
    /// admission policy.
    pub fn try_new_compat(
        d_in: usize,
        hidden: usize,
        d_out: usize,
        device: &Device,
    ) -> Result<Self, ConfigError> {
        Self::check(d_in, hidden, d_out)?;
        Ok(Self::new(d_in, hidden, d_out, device))
    }

    /// The validation of [`Self::try_new_compat`], without creating parameters.
    pub(crate) fn check(d_in: usize, hidden: usize, d_out: usize) -> Result<(), ConfigError> {
        require_positive("mlp dimensions", &[d_in, hidden, d_out])?;
        let first = linear_parameters(d_in, hidden, "mlp parameter count")?;
        let second = linear_parameters(hidden, d_out, "mlp parameter count")?;
        checked_parameter_bytes(&[first, second], "mlp parameter bytes")
    }

    pub(crate) fn new(d_in: usize, hidden: usize, d_out: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(d_in, hidden).init(device),
            fc2: LinearConfig::new(hidden, d_out).init(device),
        }
    }

    pub(crate) fn new_keyed(
        d_in: usize,
        hidden: usize,
        d_out: usize,
        device: &Device,
        key: crate::internal::random::NoiseKey,
        stream: crate::internal::random::StreamId,
        path: &str,
    ) -> Self {
        Self {
            fc1: keyed_linear(d_in, hidden, device, key, stream, &format!("{path}.fc1")),
            fc2: keyed_linear(hidden, d_out, device, key, stream, &format!("{path}.fc2")),
        }
    }
    /// Maps `x:[batch, d_in]` to `[batch, d_out]`, with a `ReLU` hidden layer.
    ///
    /// The configured layer widths determine the expected input and output widths.
    /// This method does not validate tensor dimensions; incompatible shapes may
    /// panic in Burn's tensor operations.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.fc2.forward(activation::relu(self.fc1.forward(x)))
    }

    /// Polyak (EMA) blend toward `live`, per parameter: `self <- tau*self + (1-tau)*live`.
    ///
    /// `tau == 0` copies `live`; `tau == 1` keeps `self`. The result is detached, so a
    /// target network takes no gradient through `live`. Draws no RNG. The caller
    /// chooses the target, `tau` and the update cadence.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] unless `tau` lies in `[0, 1]`,
    /// [`ModelError::Shape`] when the layer shapes differ, and
    /// [`ModelError::DeviceMismatch`] when the networks differ in device or autodiff mode.
    pub fn soft_update(self, live: &Self, tau: f32) -> Result<Self, ModelError> {
        if !(0.0..=1.0).contains(&tau) {
            return Err(ModelError::InvalidInput(
                "soft update tau must be between 0 and 1",
            ));
        }
        self.check_blendable(live)?;
        Ok(Self {
            fc1: blend_linear(self.fc1, &live.fc1, tau),
            fc2: blend_linear(self.fc2, &live.fc2, tau),
        })
    }

    fn check_blendable(&self, live: &Self) -> Result<(), ModelError> {
        let (ours, theirs) = (self.fc1.weight.val(), live.fc1.weight.val());
        if ours.device() != theirs.device() || ours.is_autodiff() != theirs.is_autodiff() {
            return Err(ModelError::DeviceMismatch);
        }
        for (ours, theirs) in [(&self.fc1, &live.fc1), (&self.fc2, &live.fc2)] {
            let (expected, actual) = (ours.weight.dims(), theirs.weight.dims());
            if expected != actual {
                return Err(ModelError::Shape {
                    field: "soft update live network",
                    expected: expected.to_vec(),
                    actual: actual.to_vec(),
                });
            }
        }
        Ok(())
    }
}

/// Per-parameter Polyak blend of two `Linear`s of one shape, each built with a bias.
fn blend_linear(mut target: Linear, live: &Linear, tau: f32) -> Linear {
    target.weight = blend_param(target.weight, &live.weight, tau);
    target.bias = target
        .bias
        .zip(live.bias.as_ref())
        .map(|(target, live)| blend_param(target, live, tau));
    target
}

fn blend_param<const D: usize>(
    target: Param<Tensor<D>>,
    live: &Param<Tensor<D>>,
    tau: f32,
) -> Param<Tensor<D>> {
    let live = live.val();
    target.map(|value| (value.mul_scalar(tau) + live.mul_scalar(1.0 - tau)).detach())
}

/// A small convolutional encoder for IMAGE observations: two stride-2 conv layers
/// (channels 16 then 32, 3×3, "same" padding → each halves the spatial size) followed
/// by a linear projection to the latent. Input is `[batch, channels, height, width]`.
#[derive(Module, Debug)]
pub struct ConvEncoder {
    conv1: Conv2d,
    conv2: Conv2d,
    head: Linear,
    channels: usize,
    height: usize,
    width: usize,
}

impl ConvEncoder {
    /// Fallible compatibility constructor for downstream composition.
    ///
    /// Validates dimensions, derived convolutional widths, and the complete F32
    /// parameter allocation size before creating any Burn parameters. This check
    /// does not impose a resource admission limit below `isize::MAX`.
    pub fn try_new_compat(
        channels: usize,
        height: usize,
        width: usize,
        latent: usize,
        device: &Device,
    ) -> Result<Self, ConfigError> {
        Self::check(channels, height, width, latent)?;
        Ok(Self::new(channels, height, width, latent, device))
    }

    /// The validation of [`Self::try_new_compat`], without creating parameters.
    pub(crate) fn check(
        channels: usize,
        height: usize,
        width: usize,
        latent: usize,
    ) -> Result<(), ConfigError> {
        require_positive(
            "convolutional encoder dimensions",
            &[channels, height, width, latent],
        )?;
        checked_product(
            &[channels, height, width],
            "convolutional encoder flat input width",
        )?;
        let h = height.div_ceil(2).div_ceil(2);
        let w = width.div_ceil(2).div_ceil(2);
        let head_width = checked_product(&[32, h, w], "convolutional encoder derived width")?;
        let conv1 = checked_sum(
            &[
                channels
                    .checked_mul(144)
                    .ok_or(ConfigError::DimensionOverflow {
                        field: "convolutional encoder parameter count",
                    })?,
                16,
            ],
            "convolutional encoder parameter count",
        )?;
        let conv2 = 32 * 16 * 9 + 32;
        let head = linear_parameters(head_width, latent, "convolutional encoder parameter count")?;
        checked_parameter_bytes(
            &[conv1, conv2, head],
            "convolutional encoder parameter bytes",
        )
    }

    pub(crate) fn new(
        channels: usize,
        height: usize,
        width: usize,
        latent: usize,
        device: &Device,
    ) -> Self {
        // Two stride-2 "same"-padding convs halve the spatial dims each (ceil).
        let h = height.div_ceil(2).div_ceil(2);
        let w = width.div_ceil(2).div_ceil(2);
        let conv = |c_in: usize, c_out: usize| {
            Conv2dConfig::new([c_in, c_out], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Same)
                .init(device)
        };
        Self {
            conv1: conv(channels, 16),
            conv2: conv(16, 32),
            head: LinearConfig::new(32 * h * w, latent).init(device),
            channels,
            height,
            width,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_keyed(
        channels: usize,
        height: usize,
        width: usize,
        latent: usize,
        device: &Device,
        key: crate::internal::random::NoiseKey,
        stream: crate::internal::random::StreamId,
        path: &str,
    ) -> Self {
        let h = height.div_ceil(2).div_ceil(2);
        let w = width.div_ceil(2).div_ceil(2);
        Self {
            conv1: keyed_conv(channels, 16, device, key, stream, &format!("{path}.conv1")),
            conv2: keyed_conv(16, 32, device, key, stream, &format!("{path}.conv2")),
            head: keyed_linear(
                32 * h * w,
                latent,
                device,
                key,
                stream,
                &format!("{path}.head"),
            ),
            channels,
            height,
            width,
        }
    }

    /// `img:[batch, channels, height, width] -> [batch, latent]` (pre-activation).
    pub fn forward(&self, img: Tensor<4>) -> Tensor<2> {
        let x = activation::relu(self.conv1.forward(img));
        let x = activation::relu(self.conv2.forward(x));
        let [b, c, h, w] = x.dims();
        self.head.forward(x.reshape([b, c * h * w]))
    }

    /// `obs:[batch, channels*height*width] -> [batch, latent]` — reshapes the flat
    /// stacked-image observation to `[batch, C, H, W]` then runs the conv stack.
    pub fn forward_flat(&self, obs: Tensor<2>) -> Tensor<2> {
        let b = obs.dims()[0];
        self.forward(obs.reshape([b, self.channels, self.height, self.width]))
    }
}

/// Vector, pixel, or ordered mixed encoder used by dynamics model.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum LatentEncoder {
    Vector(Mlp),
    Pixel(ConvEncoder),
    Mixed(MixedEncoder),
}
impl LatentEncoder {
    /// Encodes `obs:[batch, input_width]` to `[batch, latent]`.
    ///
    /// `input_width` is the configured MLP width for `Vector`, the configured
    /// `channels * height * width` for `Pixel`, or the packed flat width for
    /// `Mixed`. This method does not validate tensor dimensions; incompatible
    /// shapes may panic in Burn's tensor operations.
    pub fn forward(&self, obs: Tensor<2>) -> Tensor<2> {
        match self {
            Self::Vector(mlp) => mlp.forward(obs),
            Self::Pixel(conv) => conv.forward_flat(obs),
            Self::Mixed(mixed) => mixed.forward(obs),
        }
    }

    /// The device of the encoder's parameters, read from one weight instead of collecting every
    /// parameter's device. A module's parameters share one device, and `to_device` and `fork`
    /// move them together, so this follows the module wherever it is moved.
    pub(crate) fn device(&self) -> Device {
        match self {
            Self::Vector(mlp) => mlp.fc1.weight.device(),
            Self::Pixel(conv) => conv.head.weight.device(),
            Self::Mixed(mixed) => mixed.fuse.weight.device(),
        }
    }
}

/// Ordered, neutral description of one component in a flat mixed observation.
/// Offsets are checked against the declaration-order packed payload by
/// [`MixedEncoder::try_new_compat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedComponentDescriptor {
    State {
        offset: usize,
        dim: usize,
    },
    Pixels {
        offset: usize,
        channels: usize,
        height: usize,
        width: usize,
    },
}

impl MixedComponentDescriptor {
    /// Checks configured mixed `parts` against the flat observation width `flat_dim`, reporting
    /// errors under the configuration field `mixed`. Nothing is allocated.
    pub(crate) fn check_parts(
        parts: &[ObservationPart],
        flat_dim: usize,
    ) -> Result<(), ConfigError> {
        if parts.is_empty() {
            return Err(invalid("mixed", "must list at least one component"));
        }
        let mut width = 0usize;
        for part in parts {
            let len = match *part {
                ObservationPart::State { dim } => Some(dim),
                ObservationPart::Pixels {
                    channels,
                    height,
                    width,
                } => channels
                    .checked_mul(height)
                    .and_then(|pixels| pixels.checked_mul(width)),
            }
            .ok_or(ConfigError::DimensionOverflow { field: "mixed" })?;
            let positive = match *part {
                ObservationPart::State { dim } => dim > 0,
                ObservationPart::Pixels {
                    channels,
                    height,
                    width,
                } => channels > 0 && height > 0 && width > 0,
            };
            if !positive {
                return Err(invalid("mixed", "component dimensions must be positive"));
            }
            width = width
                .checked_add(len)
                .ok_or(ConfigError::DimensionOverflow { field: "mixed" })?;
        }
        if width != flat_dim {
            return Err(invalid(
                "mixed",
                "component widths must sum to the observation width",
            ));
        }
        Ok(())
    }

    /// The descriptors of `parts` packed end to end from offset zero. The caller has checked
    /// `parts` with [`Self::check_parts`], so no offset overflows.
    pub(crate) fn packed(parts: &[ObservationPart]) -> Vec<Self> {
        let mut offset = 0;
        parts
            .iter()
            .map(|part| {
                let descriptor = match *part {
                    ObservationPart::State { dim } => Self::State { offset, dim },
                    ObservationPart::Pixels {
                        channels,
                        height,
                        width,
                    } => Self::Pixels {
                        offset,
                        channels,
                        height,
                        width,
                    },
                };
                offset += descriptor.len();
                descriptor
            })
            .collect()
    }

    fn len(self) -> usize {
        match self {
            Self::State { dim, .. } => dim,
            Self::Pixels {
                channels,
                height,
                width,
                ..
            } => channels * height * width,
        }
    }
}

/// State branch of a mixed encoder.
#[derive(Module, Debug)]
pub struct MixedStatePart {
    pub mlp: Mlp,
    pub offset: usize,
    pub dim: usize,
}

/// Pixel branch of a mixed encoder.
#[derive(Module, Debug)]
pub struct MixedPixelsPart {
    pub conv: ConvEncoder,
    pub offset: usize,
    pub len: usize,
}

/// One ordered branch of a mixed encoder.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MixedPart {
    State(MixedStatePart),
    Pixels(MixedPixelsPart),
}

/// Ordered component encoders fused back to one latent feature vector.
#[derive(Module, Debug)]
pub struct MixedEncoder {
    pub parts: Vec<MixedPart>,
    pub fuse: Linear,
}

impl MixedEncoder {
    /// Checked compatibility constructor for a declaration-ordered flat payload.
    /// All descriptor, derived-width, and aggregate parameter-byte checks complete
    /// before the first Burn allocation.
    pub fn try_new_compat(
        parts: &[MixedComponentDescriptor],
        flat_dim: usize,
        hidden: usize,
        latent: usize,
        device: &Device,
    ) -> Result<Self, ConfigError> {
        Self::check(parts, flat_dim, hidden, latent)?;
        Ok(Self::new(parts, hidden, latent, device))
    }

    /// The validation of [`Self::try_new_compat`], without creating parameters; returns the
    /// encoder's parameter count.
    pub(crate) fn check(
        parts: &[MixedComponentDescriptor],
        flat_dim: usize,
        hidden: usize,
        latent: usize,
    ) -> Result<usize, ConfigError> {
        require_positive("mixed encoder dimensions", &[flat_dim, hidden, latent])?;
        if parts.is_empty() {
            return Err(invalid("mixed encoder components", "must not be empty"));
        }
        let mut cursor = 0usize;
        let mut parameters = Vec::with_capacity(parts.len() + 1);
        for part in parts {
            let (offset, len, count) = match *part {
                MixedComponentDescriptor::State { offset, dim } => {
                    require_positive("mixed state dimensions", &[dim])?;
                    (
                        offset,
                        dim,
                        linear_parameters(dim, hidden, "mixed parameter count")?
                            .checked_add(linear_parameters(
                                hidden,
                                latent,
                                "mixed parameter count",
                            )?)
                            .ok_or(ConfigError::DimensionOverflow {
                                field: "mixed parameter count",
                            })?,
                    )
                }
                MixedComponentDescriptor::Pixels {
                    offset,
                    channels,
                    height,
                    width,
                } => {
                    require_positive("mixed pixel dimensions", &[channels, height, width])?;
                    let len =
                        checked_product(&[channels, height, width], "mixed pixel component width")?;
                    let h = height.div_ceil(2).div_ceil(2);
                    let w = width.div_ceil(2).div_ceil(2);
                    let head_width = checked_product(&[32, h, w], "mixed pixel derived width")?;
                    let conv1 = channels
                        .checked_mul(144)
                        .and_then(|n| n.checked_add(16))
                        .ok_or(ConfigError::DimensionOverflow {
                            field: "mixed parameter count",
                        })?;
                    let conv2 = 32 * 16 * 9 + 32;
                    let head = linear_parameters(head_width, latent, "mixed parameter count")?;
                    let count = checked_sum(&[conv1, conv2, head], "mixed parameter count")?;
                    (offset, len, count)
                }
            };
            if offset != cursor {
                return Err(invalid(
                    "mixed component offset",
                    "components must be contiguous and ordered",
                ));
            }
            cursor = cursor
                .checked_add(len)
                .ok_or(ConfigError::DimensionOverflow {
                    field: "mixed observation width",
                })?;
            if cursor > flat_dim {
                return Err(invalid(
                    "mixed observation width",
                    "component range exceeds flat width",
                ));
            }
            parameters.push(count);
        }
        if cursor != flat_dim {
            return Err(invalid(
                "mixed observation width",
                "component ranges must cover flat width",
            ));
        }
        let fuse_width = parts
            .len()
            .checked_mul(latent)
            .ok_or(ConfigError::DimensionOverflow {
                field: "mixed fuse width",
            })?;
        let fuse = linear_parameters(fuse_width, latent, "mixed parameter count")?;
        parameters.push(fuse);
        checked_parameter_bytes(&parameters, "mixed parameter bytes")?;
        checked_sum(&parameters, "mixed parameter bytes")
    }

    /// Builds the branches in `parts` order and then the fuse layer with Burn's initializers.
    /// The caller has validated `parts` with [`Self::check`].
    pub(crate) fn new(
        parts: &[MixedComponentDescriptor],
        hidden: usize,
        latent: usize,
        device: &Device,
    ) -> Self {
        let modules = parts
            .iter()
            .map(|part| match *part {
                MixedComponentDescriptor::State { offset, dim } => {
                    MixedPart::State(MixedStatePart {
                        mlp: Mlp::new(dim, hidden, latent, device),
                        offset,
                        dim,
                    })
                }
                MixedComponentDescriptor::Pixels {
                    offset,
                    channels,
                    height,
                    width,
                } => MixedPart::Pixels(MixedPixelsPart {
                    conv: ConvEncoder::new(channels, height, width, latent, device),
                    offset,
                    len: channels * height * width,
                }),
            })
            .collect();
        Self {
            parts: modules,
            fuse: LinearConfig::new(parts.len() * latent, latent).init(device),
        }
    }

    /// Keyed counterpart of [`Self::new`]. Branch `i` draws from `{path}.{i}.{state}` (MLP
    /// `fc1`/`fc2`) or `{path}.{i}.{pixels}` (`conv1`/`conv2`/`head`), with the branch names
    /// given by `[state, pixels]`, and the fuse layer from `{path}.fuse`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_keyed(
        parts: &[MixedComponentDescriptor],
        hidden: usize,
        latent: usize,
        device: &Device,
        key: crate::internal::random::NoiseKey,
        stream: crate::internal::random::StreamId,
        path: &str,
        [state, pixels]: [&str; 2],
    ) -> Self {
        let modules = parts
            .iter()
            .enumerate()
            .map(|(index, part)| match *part {
                MixedComponentDescriptor::State { offset, dim } => {
                    MixedPart::State(MixedStatePart {
                        mlp: Mlp::new_keyed(
                            dim,
                            hidden,
                            latent,
                            device,
                            key,
                            stream,
                            &format!("{path}.{index}.{state}"),
                        ),
                        offset,
                        dim,
                    })
                }
                MixedComponentDescriptor::Pixels {
                    offset,
                    channels,
                    height,
                    width,
                } => MixedPart::Pixels(MixedPixelsPart {
                    conv: ConvEncoder::new_keyed(
                        channels,
                        height,
                        width,
                        latent,
                        device,
                        key,
                        stream,
                        &format!("{path}.{index}.{pixels}"),
                    ),
                    offset,
                    len: channels * height * width,
                }),
            })
            .collect();
        Self {
            parts: modules,
            fuse: keyed_linear(
                parts.len() * latent,
                latent,
                device,
                key,
                stream,
                &format!("{path}.fuse"),
            ),
        }
    }

    /// Encodes the packed observation `obs:[batch, flat_dim]` to `[batch, latent]`.
    ///
    /// Components occupy contiguous ranges in `parts` order. The compatibility
    /// constructor validates those ranges; callers constructing an encoder
    /// directly must preserve them. This method does not validate the runtime
    /// observation width, and incompatible shapes may panic in Burn's slicing or
    /// tensor operations.
    pub fn forward(&self, obs: Tensor<2>) -> Tensor<2> {
        let batch = obs.dims()[0];
        let features = self
            .parts
            .iter()
            .map(|part| match part {
                MixedPart::State(p) => p
                    .mlp
                    .forward(obs.clone().slice([0..batch, p.offset..p.offset + p.dim])),
                MixedPart::Pixels(p) => p
                    .conv
                    .forward_flat(obs.clone().slice([0..batch, p.offset..p.offset + p.len])),
            })
            .collect();
        self.fuse.forward(Tensor::cat(features, 1))
    }
}

/// Minimal GRU cell (Burn's public `Gru::forward` only returns the hidden
/// sequence, not the final state, so we own a single-step cell).
#[derive(Module, Debug)]
pub struct GruCell {
    update: Linear,
    reset: Linear,
    candidate: Linear,
}

impl GruCell {
    /// Fallible compatibility constructor for downstream composition.
    /// Checks positive dimensions, derived input width, and total F32 parameter
    /// bytes before creating any Burn parameters.
    pub fn try_new_compat(
        d_in: usize,
        d_hidden: usize,
        device: &Device,
    ) -> Result<Self, ConfigError> {
        Self::check(d_in, d_hidden)?;
        Ok(Self::new(d_in, d_hidden, device))
    }

    /// The validation of [`Self::try_new_compat`], without creating parameters.
    pub(crate) fn check(d_in: usize, d_hidden: usize) -> Result<(), ConfigError> {
        require_positive("GRU dimensions", &[d_in, d_hidden])?;
        let width = d_in
            .checked_add(d_hidden)
            .ok_or(ConfigError::DimensionOverflow {
                field: "GRU derived width",
            })?;
        let one = linear_parameters(width, d_hidden, "GRU parameter count")?;
        let total = one.checked_mul(3).ok_or(ConfigError::DimensionOverflow {
            field: "GRU parameter count",
        })?;
        checked_parameter_bytes(&[total], "GRU parameter bytes")
    }

    pub(crate) fn new(d_in: usize, d_hidden: usize, device: &Device) -> Self {
        Self {
            update: LinearConfig::new(d_in + d_hidden, d_hidden).init(device),
            reset: LinearConfig::new(d_in + d_hidden, d_hidden).init(device),
            candidate: LinearConfig::new(d_in + d_hidden, d_hidden).init(device),
        }
    }
    pub(crate) fn new_keyed(
        d_in: usize,
        d_hidden: usize,
        device: &Device,
        key: crate::internal::random::NoiseKey,
        stream: crate::internal::random::StreamId,
    ) -> Self {
        let width = d_in + d_hidden;
        Self {
            update: keyed_linear(width, d_hidden, device, key, stream, "gru.update"),
            reset: keyed_linear(width, d_hidden, device, key, stream, "gru.reset"),
            candidate: keyed_linear(width, d_hidden, device, key, stream, "gru.candidate"),
        }
    }
    /// `x:[B,d_in], h:[B,d_hidden] -> h':[B,d_hidden]`.
    ///
    /// This method does not validate input widths or matching batch sizes;
    /// incompatible shapes may panic in Burn's tensor operations.
    pub fn step(&self, x: Tensor<2>, h: Tensor<2>) -> Tensor<2> {
        let xh = Tensor::cat(vec![x.clone(), h.clone()], 1);
        let z = activation::sigmoid(self.update.forward(xh.clone()));
        let r = activation::sigmoid(self.reset.forward(xh));
        let xr = Tensor::cat(vec![x, r.mul(h.clone())], 1);
        let n = activation::tanh(self.candidate.forward(xr));
        // h' = (1 - z) * n + z * h
        z.clone().neg().add_scalar(1.0).mul(n) + z.mul(h)
    }
}

fn invalid(field: &'static str, reason: &'static str) -> ConfigError {
    ConfigError::Invalid { field, reason }
}

fn require_positive(field: &'static str, values: &[usize]) -> Result<(), ConfigError> {
    if values.contains(&0) {
        return Err(invalid(field, "dimensions must be greater than zero"));
    }
    Ok(())
}

fn checked_product(values: &[usize], field: &'static str) -> Result<usize, ConfigError> {
    values
        .iter()
        .try_fold(1usize, |value, next| value.checked_mul(*next))
        .ok_or(ConfigError::DimensionOverflow { field })
}

fn checked_sum(values: &[usize], field: &'static str) -> Result<usize, ConfigError> {
    values
        .iter()
        .try_fold(0usize, |value, next| value.checked_add(*next))
        .ok_or(ConfigError::DimensionOverflow { field })
}

fn linear_parameters(
    input: usize,
    output: usize,
    field: &'static str,
) -> Result<usize, ConfigError> {
    input
        .checked_mul(output)
        .and_then(|weights| weights.checked_add(output))
        .ok_or(ConfigError::DimensionOverflow { field })
}

fn checked_parameter_bytes(counts: &[usize], field: &'static str) -> Result<(), ConfigError> {
    let elements = checked_sum(counts, field)?;
    let bytes = elements
        .checked_mul(size_of::<f32>())
        .ok_or(ConfigError::DimensionOverflow { field })?;
    if bytes > isize::MAX as usize {
        return Err(invalid(
            field,
            "F32 parameter allocation exceeds isize::MAX bytes",
        ));
    }
    Ok(())
}

fn keyed_linear(
    d_in: usize,
    d_out: usize,
    device: &Device,
    key: crate::internal::random::NoiseKey,
    stream: crate::internal::random::StreamId,
    path: &str,
) -> Linear {
    let bound = 1.0 / (d_in as f32).sqrt();
    Linear {
        weight: Param::from_tensor(keyed_tensor(
            [d_in, d_out],
            &format!("{path}.weight"),
            bound,
            device,
            key,
            stream,
        )),
        bias: Some(Param::from_tensor(keyed_tensor(
            [d_out],
            &format!("{path}.bias"),
            bound,
            device,
            key,
            stream,
        ))),
    }
}

fn keyed_conv(
    channels_in: usize,
    channels_out: usize,
    device: &Device,
    key: crate::internal::random::NoiseKey,
    stream: crate::internal::random::StreamId,
    path: &str,
) -> Conv2d {
    let fan_in = channels_in * 3 * 3;
    let bound = 1.0 / (fan_in as f32).sqrt();
    Conv2d {
        weight: Param::from_tensor(keyed_tensor(
            [channels_out, channels_in, 3, 3],
            &format!("{path}.weight"),
            bound,
            device,
            key,
            stream,
        )),
        bias: Some(Param::from_tensor(keyed_tensor(
            [channels_out],
            &format!("{path}.bias"),
            bound,
            device,
            key,
            stream,
        ))),
        stride: [2, 2],
        kernel_size: [3, 3],
        dilation: [1, 1],
        groups: 1,
        padding: PaddingConfig2d::Same,
    }
}

fn keyed_tensor<const D: usize>(
    dims: [usize; D],
    path: &str,
    bound: f32,
    device: &Device,
    key: crate::internal::random::NoiseKey,
    stream: crate::internal::random::StreamId,
) -> Tensor<D> {
    let elements = dims.iter().product::<usize>();
    let path_id = crate::internal::random::parameter_path_id(path);
    let values = (0..elements)
        .map(|index| {
            crate::internal::random::parameter_uniform(
                key,
                stream,
                path_id,
                index as u64,
                -bound,
                bound,
            )
        })
        .collect();
    Tensor::from_data(burn::tensor::TensorData::new(values, dims), device)
}

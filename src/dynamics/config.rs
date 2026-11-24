//! Layered dynamics model configuration: sparse [`ConfigInput`] layers resolved over the versioned
//! built-in defaults into a validated [`ResolvedConfig`].

use super::identity::SemanticFields;
use crate::config::{self, Field, LayeredResolution, ObservationPart, ResolutionReport};
use crate::data::{ActionSchema, TransitionBatchInput, ValidatedBatch};
use crate::dynamics::core::DynamicsConfig;
use crate::dynamics::losses::Objective;
use crate::error::{ConfigError, DataError};
use crate::internal::nn::{MixedComponentDescriptor, MixedEncoder};

// Bound total resolution allocations to the inference snapshot resource limit (1 GiB).
const MAX_MODEL_PARAMETER_ELEMENTS: usize = 256 * 1024 * 1024;
const MAX_RESOLUTION_ALLOCATION_BYTES: usize = 1024 * 1024 * 1024;

/// Identifier for the built-in dynamics model defaults used when resolving configuration layers.
///
/// Changing these defaults requires a new version so resolution reports can identify the
/// defaults that produced a configuration.
pub const DYNAMICS_DEFAULTS_VERSION: &str = "dynamics-defaults-v1";

/// Sparse dynamics model configuration layer.
///
/// Outside this crate, build a layer with [`ConfigInput::new`] or `ConfigInput::default()`
/// followed by field assignment; the type is `#[non_exhaustive]`, so struct literals are not
/// available there.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ConfigInput {
    /// Width of the recurrent state `h` and of the prior, posterior, decoder and head MLPs'
    /// hidden layers; default 128, must be positive.
    pub hidden: Field<usize>,
    /// Number of categorical variables in the stochastic latent `z`; default 8, must be positive.
    pub groups: Field<usize>,
    /// Classes per latent categorical; default 8, must be positive. The latent width is
    /// `groups * classes`.
    pub classes: Field<usize>,
    /// Encoder output width, which the posterior reads beside `h`; default 128, must be positive.
    pub feature: Field<usize>,
    /// Flat observation width, which the decoder reconstructs; default 4, must be positive.
    pub obs_dim: Field<usize>,
    /// Action width; default 2. Zero builds an action-free model.
    pub n_actions: Field<usize>,
    /// Optional `(channels, height, width)` image shape selecting a convolutional encoder over
    /// the flat observation; its product must equal `obs_dim`. Default `None`, which with no
    /// `mixed` parts selects the vector MLP encoder.
    pub pixel: Field<Option<(usize, usize, usize)>>,
    /// Optional packed mixed-observation parts, exclusive with `pixel`; their widths sum to
    /// `obs_dim`. See [`ObservationPart`].
    pub mixed: Field<Option<Vec<ObservationPart>>>,
    /// Fraction of a uniform distribution mixed into each latent categorical,
    /// `(1 - unimix) * softmax + unimix / classes`; default 0, must be finite and in `[0, 1)`.
    pub unimix: Field<f32>,
    /// Reward head size: 0 or 1 selects a scalar head, 2 to 2^24 a symlog two-hot categorical
    /// head with this many bins; default 0.
    pub reward_bins: Field<usize>,
    /// Half-width of the two-hot grid `[-range, range]` in symlog space; default 6. The scalar
    /// head ignores it, so it must keep the default there.
    pub reward_symlog_range: Field<f32>,
    /// Meaning of the action columns; its width must equal `n_actions`. When no layer sets it,
    /// resolution derives a continuous schema with `f32::MIN`/`f32::MAX` bounds, `unitless`
    /// units and `identity` preprocessing; clearing it is an error.
    pub action_schema: Field<ActionSchema>,
}

#[derive(Clone, Debug)]
pub(crate) struct RequestedConfig {
    raw: DynamicsConfig,
    report: ResolutionReport,
    action_schema: Option<ActionSchema>,
}

/// A validated dynamics model configuration ready for model construction.
///
/// Resolution guarantees positive hidden, group, class, feature, and observation dimensions;
/// representable derived dimensions and resolution allocations capped at 256 Mi f32 model
/// parameters and 1 GiB total; a valid optional pixel shape; valid reward-head settings; and an
/// action schema whose width matches `n_actions`. Its `latent_dim` is the checked product of
/// `groups` and `classes`. The resolution report records the field sources and defaults version
/// used to produce these values.
#[derive(Clone, Debug)]
pub struct ResolvedConfig {
    pub(crate) raw: DynamicsConfig,
    report: ResolutionReport,
    latent_dim: usize,
    action_schema: ActionSchema,
}

impl ConfigInput {
    /// A layer that sets the environment-derived `obs_dim` and `n_actions` and inherits every
    /// other field.
    pub fn new(obs_dim: usize, n_actions: usize) -> Self {
        Self {
            hidden: Field::Inherit,
            groups: Field::Inherit,
            classes: Field::Inherit,
            feature: Field::Inherit,
            obs_dim: Field::Set(obs_dim),
            n_actions: Field::Set(n_actions),
            pixel: Field::Inherit,
            mixed: Field::Inherit,
            unimix: Field::Inherit,
            reward_bins: Field::Inherit,
            reward_symlog_range: Field::Inherit,
            action_schema: Field::Inherit,
        }
    }

    /// Resolve `layers` over the built-in defaults (`dynamics-defaults-v1`): every field but
    /// `pixel`, `mixed` and `action_schema` is required with a default, `pixel` and `mixed` are
    /// optional, and an unset `action_schema` is derived from `n_actions` at validation. An empty
    /// layer list is the defaults.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::ClearRequired`] if a layer clears a required field or
    /// `action_schema`. Returns [`ConfigError::Invalid`] for invalid dimensions, `unimix`,
    /// pixel shape, mixed parts (empty, a zero dimension, widths not summing to `obs_dim`, or set
    /// together with `pixel`), reward settings, or action schema. Returns
    /// [`ConfigError::DimensionOverflow`] if a derived dimension or allocation size cannot be
    /// represented, or resolution allocations exceed the 256 Mi-element / 1 GiB ceilings.
    pub fn resolve_layers(layers: &[Self]) -> Result<ResolvedConfig, ConfigError> {
        let defaults = DynamicsConfig::default();
        let mut layered = LayeredResolution::new(layers);
        // Field order is the report's entry order and the error precedence.
        let raw = DynamicsConfig {
            hidden: layered.with_default("hidden", defaults.hidden, |l| &l.hidden)?,
            groups: layered.with_default("groups", defaults.groups, |l| &l.groups)?,
            classes: layered.with_default("classes", defaults.classes, |l| &l.classes)?,
            feature: layered.with_default("feature", defaults.feature, |l| &l.feature)?,
            obs_dim: layered.with_default("obs_dim", defaults.obs_dim, |l| &l.obs_dim)?,
            n_actions: layered.with_default("n_actions", defaults.n_actions, |l| &l.n_actions)?,
            pixel: layered.optional("pixel", defaults.pixel, |l| &l.pixel)?,
            mixed: layered.optional("mixed", defaults.mixed.clone(), |l| &l.mixed)?,
            unimix: layered.with_default("unimix", defaults.unimix, |l| &l.unimix)?,
            reward_bins: layered
                .with_default("reward_bins", defaults.reward_bins, |l| &l.reward_bins)?,
            reward_symlog_range: layered.with_default(
                "reward_symlog_range",
                defaults.reward_symlog_range,
                |l| &l.reward_symlog_range,
            )?,
            ..defaults
        };
        let action_schema = layered.derived("action_schema", |l| &l.action_schema)?;
        RequestedConfig {
            raw,
            report: layered.finish(DYNAMICS_DEFAULTS_VERSION),
            action_schema,
        }
        .validate()
    }
}

impl RequestedConfig {
    fn validate(self) -> Result<ResolvedConfig, ConfigError> {
        let c = &self.raw;
        validate_core_config(c)?;
        let (latent_dim, model_parameter_count) = model_size(c)?;
        validate_pixel_shape(c)?;
        validate_reward_head(c)?;
        validate_resolution_allocation(
            model_parameter_count,
            c.n_actions,
            self.action_schema.is_none(),
        )?;
        let action_schema = resolve_action_schema(self.action_schema, c.n_actions)?;
        Ok(ResolvedConfig {
            raw: self.raw,
            report: self.report,
            latent_dim,
            action_schema,
        })
    }
}

fn validate_core_config(c: &DynamicsConfig) -> Result<(), ConfigError> {
    c.check_positive_dimensions("must be greater than zero")?;
    if !(0.0..1.0).contains(&c.unimix) {
        return Err(ConfigError::Invalid {
            field: "unimix",
            reason: "must be finite and in [0, 1)",
        });
    }
    Ok(())
}

fn model_size(c: &DynamicsConfig) -> Result<(usize, usize), ConfigError> {
    let latent = c
        .groups
        .checked_mul(c.classes)
        .ok_or(ConfigError::DimensionOverflow {
            field: "latent_dim",
        })?;
    let transition_input =
        latent
            .checked_add(c.n_actions)
            .ok_or(ConfigError::DimensionOverflow {
                field: "transition_input",
            })?;
    let gru_input = transition_input
        .checked_add(c.hidden)
        .ok_or(ConfigError::DimensionOverflow { field: "gru_input" })?;
    let posterior_input =
        c.hidden
            .checked_add(c.feature)
            .ok_or(ConfigError::DimensionOverflow {
                field: "posterior_input",
            })?;
    let decoder_input = c
        .hidden
        .checked_add(latent)
        .ok_or(ConfigError::DimensionOverflow {
            field: "decoder_input",
        })?;
    validate_mixed_config(c)?;
    let model_parameter_count = parameter_count(
        c,
        latent,
        transition_input,
        gru_input,
        posterior_input,
        decoder_input,
    )?;
    Ok((latent, model_parameter_count))
}

fn validate_mixed_config(c: &DynamicsConfig) -> Result<(), ConfigError> {
    if let Some(parts) = &c.mixed {
        if c.pixel.is_some() {
            return Err(ConfigError::Invalid {
                field: "mixed",
                reason: "cannot be combined with pixel",
            });
        }
        MixedComponentDescriptor::check_parts(parts, c.obs_dim)?;
    }
    Ok(())
}

fn validate_pixel_shape(c: &DynamicsConfig) -> Result<(), ConfigError> {
    if let Some((channels, height, width)) = c.pixel {
        let pixels = channels
            .checked_mul(height)
            .and_then(|x| x.checked_mul(width))
            .ok_or(ConfigError::DimensionOverflow { field: "pixel" })?;
        // Core validation guarantees positive obs_dim, so this equality also rejects zero axes.
        if pixels != c.obs_dim {
            return Err(ConfigError::Invalid {
                field: "pixel",
                reason: "must have positive dimensions whose product equals obs_dim",
            });
        }
    }
    Ok(())
}

fn validate_reward_head(c: &DynamicsConfig) -> Result<(), ConfigError> {
    if c.reward_bins >= 2 {
        if c.reward_bins > crate::twohot::MAX_EXACT_BINS {
            return Err(ConfigError::Invalid {
                field: "reward_bins",
                reason: "must be representable as an F32 grid index (at most 2^24)",
            });
        }
        if crate::twohot::validate_grid(c.reward_bins, c.reward_symlog_range).is_err() {
            return Err(ConfigError::Invalid {
                field: "reward_symlog_range",
                reason: "must produce a strictly increasing F32 grid with finite inverse symlog",
            });
        }
    } else if c.reward_symlog_range != DynamicsConfig::default().reward_symlog_range {
        return Err(ConfigError::Invalid {
            field: "reward_symlog_range",
            reason: "is ignored by the scalar reward head and must use its default",
        });
    }
    Ok(())
}

fn validate_resolution_allocation(
    model_parameter_count: usize,
    n_actions: usize,
    has_default_action_schema: bool,
) -> Result<(), ConfigError> {
    let model_parameter_bytes = model_parameter_count
        .checked_mul(size_of::<f32>())
        .filter(|_| model_parameter_count <= MAX_MODEL_PARAMETER_ELEMENTS)
        .ok_or(ConfigError::DimensionOverflow {
            field: "model_parameters",
        })?;
    let schema_bytes = if has_default_action_schema {
        default_action_schema_allocation_bytes(n_actions)?
    } else {
        0
    };
    model_parameter_bytes
        .checked_add(schema_bytes)
        .filter(|bytes| {
            *bytes <= MAX_RESOLUTION_ALLOCATION_BYTES && isize::try_from(*bytes).is_ok()
        })
        .ok_or(ConfigError::DimensionOverflow {
            field: "model_parameters",
        })?;
    Ok(())
}

fn resolve_action_schema(
    schema: Option<ActionSchema>,
    n_actions: usize,
) -> Result<ActionSchema, ConfigError> {
    let schema = match schema {
        Some(schema) => schema,
        None => default_action_schema(n_actions)?,
    };
    config::validate_action_schema(&schema, n_actions, "schema width must equal n_actions")?;
    Ok(schema)
}

fn default_action_schema(n_actions: usize) -> Result<ActionSchema, ConfigError> {
    let allocation_error = || ConfigError::Invalid {
        field: "n_actions",
        reason: "default action schema allocation failed",
    };
    let mut lower_bounds = Vec::new();
    lower_bounds
        .try_reserve_exact(n_actions)
        .map_err(|_| allocation_error())?;
    lower_bounds.resize(n_actions, f32::MIN);

    let mut upper_bounds = Vec::new();
    upper_bounds
        .try_reserve_exact(n_actions)
        .map_err(|_| allocation_error())?;
    upper_bounds.resize(n_actions, f32::MAX);

    let mut units = Vec::new();
    units
        .try_reserve_exact(n_actions)
        .map_err(|_| allocation_error())?;
    for _ in 0..n_actions {
        let mut unit = String::new();
        unit.try_reserve_exact("unitless".len())
            .map_err(|_| allocation_error())?;
        unit.push_str("unitless");
        units.push(unit);
    }

    Ok(ActionSchema::Continuous {
        lower_bounds,
        upper_bounds,
        units,
        preprocessing: "identity".to_owned(),
    })
}

fn default_action_schema_allocation_bytes(n_actions: usize) -> Result<usize, ConfigError> {
    // Two f32 bound buffers, one String header per unit, each unit's 8-byte buffer,
    // and the preprocessing string's 8-byte buffer.
    n_actions
        .checked_mul(2 * size_of::<f32>() + size_of::<String>() + "unitless".len())
        .and_then(|bytes| bytes.checked_add("identity".len()))
        .ok_or(ConfigError::DimensionOverflow {
            field: "model_parameters",
        })
}

fn parameter_count(
    c: &DynamicsConfig,
    latent: usize,
    transition_input: usize,
    gru_input: usize,
    posterior_input: usize,
    decoder_input: usize,
) -> Result<usize, ConfigError> {
    let (mut total, pixel_features) = match (c.pixel, &c.mixed) {
        // `validate` has checked the parts, so they pack without overflow.
        (_, Some(parts)) => (
            MixedEncoder::check(
                &MixedComponentDescriptor::packed(parts),
                c.obs_dim,
                c.feature,
                c.feature,
            )
            .map_err(|_| ConfigError::DimensionOverflow { field: "mixed" })?,
            None,
        ),
        (Some((channels, height, width)), None) => {
            let conv1 = channels
                .checked_mul(16)
                .and_then(|n| n.checked_mul(3 * 3))
                .and_then(|n| n.checked_add(16 * 3 * 3))
                .ok_or(ConfigError::DimensionOverflow { field: "pixel" })?;
            let conv2 = 16usize
                .checked_mul(32)
                .and_then(|n| n.checked_mul(3 * 3))
                .and_then(|n| n.checked_add(32 * 3 * 3))
                .ok_or(ConfigError::DimensionOverflow { field: "pixel" })?;
            let conv_height = height.div_ceil(2).div_ceil(2);
            let conv_width = width.div_ceil(2).div_ceil(2);
            let conv_features = 32usize
                .checked_mul(conv_height)
                .and_then(|n| n.checked_mul(conv_width))
                .ok_or(ConfigError::DimensionOverflow { field: "pixel" })?;
            (
                conv1
                    .checked_add(conv2)
                    .ok_or(ConfigError::DimensionOverflow {
                        field: "model_parameters",
                    })?,
                Some(conv_features),
            )
        }
        (None, None) => (0, None),
    };
    let mut add_linear = |input: usize, hidden: usize, output: usize| {
        for count in [
            input.checked_mul(hidden),
            Some(hidden),
            hidden.checked_mul(output),
            Some(output),
        ] {
            let Some(count) = count else {
                return Err(ConfigError::DimensionOverflow {
                    field: "model_parameters",
                });
            };
            total = total
                .checked_add(count)
                .ok_or(ConfigError::DimensionOverflow {
                    field: "model_parameters",
                })?;
        }
        Ok(())
    };

    match (pixel_features, &c.mixed) {
        (_, Some(_)) => {}
        (Some(conv_features), None) => {
            add_linear(conv_features, c.feature, c.feature)?;
        }
        (None, None) => add_linear(c.obs_dim, c.feature, c.feature)?,
    }
    for _ in 0..3 {
        add_linear(gru_input, c.hidden, c.hidden)?;
    }
    add_linear(c.hidden, c.hidden, latent)?;
    add_linear(posterior_input, c.hidden, latent)?;
    add_linear(decoder_input, c.hidden, c.obs_dim)?;
    let reward_width = if c.reward_bins >= 2 { c.reward_bins } else { 1 };
    add_linear(transition_input, c.hidden, reward_width)?;
    add_linear(transition_input, c.hidden, 1)?;
    Ok(total)
}

impl ResolvedConfig {
    /// Validate a legacy-compatible batch against this resolved dynamics model's dimensions.
    ///
    /// The returned batch has already passed general batch validation and has observation and
    /// action widths matching this configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::error::DataError`] if the input batch is malformed or its observation
    /// or action width differs from this configuration.
    pub fn validate_batch(&self, input: TransitionBatchInput) -> Result<ValidatedBatch, DataError> {
        let batch = ValidatedBatch::try_from(input)?;
        for (field, expected, actual) in [
            ("observations", self.obs_dim(), batch.obs_dim()),
            ("actions", self.action_dim(), batch.action_dim()),
        ] {
            if expected != actual {
                return Err(DataError::Shape {
                    field,
                    expected: vec![expected],
                    actual: vec![actual],
                });
            }
        }
        Ok(batch)
    }

    pub(crate) fn legacy(&self, objective: &Objective) -> DynamicsConfig {
        let mut config = self.raw.clone();
        config.free_bits = objective.free_bits();
        config.kl_balance = objective.kl_balance();
        config.kl_scale = objective.kl_scale();
        config
    }
    pub(crate) fn model_config(&self) -> DynamicsConfig {
        self.legacy(&Objective::default())
    }
    /// Width of the recurrent state `h`.
    pub fn hidden(&self) -> usize {
        self.raw.hidden
    }
    /// Flat observation width; batches and model inputs must match it.
    pub fn obs_dim(&self) -> usize {
        self.raw.obs_dim
    }
    /// The resolved `n_actions`, which batches and model inputs must match; zero for an
    /// action-free model.
    pub fn action_dim(&self) -> usize {
        self.raw.n_actions
    }
    /// Encoder output width, the resolved `feature`.
    pub fn feature_dim(&self) -> usize {
        self.raw.feature
    }
    /// Width of the flattened stochastic latent `z`, `groups * classes`.
    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }
    /// Per-field provenance (the final operation and the layer or default it came from) and the
    /// defaults version, here [`DYNAMICS_DEFAULTS_VERSION`].
    pub fn resolution_report(&self) -> &ResolutionReport {
        &self.report
    }
    /// The schema a layer set, or the one derived from `n_actions` when none did.
    pub fn action_schema(&self) -> &ActionSchema {
        &self.action_schema
    }
    /// The packed mixed-observation parts when the model uses a mixed encoder.
    pub fn mixed(&self) -> Option<&[ObservationPart]> {
        self.raw.mixed.as_deref()
    }

    /// The model-semantic fields (topology, schemas, sampling semantics and output meaning) that
    /// the carry and manifest identities encode.
    pub(crate) fn semantic_fields(&self) -> SemanticFields<'_> {
        let c = &self.raw;
        SemanticFields {
            hidden: c.hidden,
            groups: c.groups,
            classes: c.classes,
            feature: c.feature,
            obs_dim: c.obs_dim,
            n_actions: c.n_actions,
            action_schema: &self.action_schema,
            pixel: c.pixel,
            mixed: c.mixed.as_deref(),
            unimix: c.unimix,
            reward_bins: c.reward_bins,
            reward_symlog_range: c.reward_symlog_range,
        }
    }
}

/// Configurations whose v1 carry and manifest identities are pinned as goldens: the defaults, one
/// that sets every model-semantic field away from them, and one with a mixed encoder, whose
/// identities alone carry the optional `mixed` member.
#[cfg(test)]
pub(crate) fn identity_fixtures() -> Vec<(&'static str, ResolvedConfig)> {
    use crate::config::Field::Set;
    vec![
        ("defaults", ConfigInput::resolve_layers(&[]).unwrap()),
        (
            "pixel-continuous-twohot",
            ConfigInput::resolve_layers(&[ConfigInput {
                hidden: Set(6),
                groups: Set(3),
                classes: Set(4),
                feature: Set(5),
                obs_dim: Set(6),
                n_actions: Set(3),
                pixel: Set(Some((2, 1, 3))),
                mixed: Field::Inherit,
                unimix: Set(0.05),
                reward_bins: Set(5),
                reward_symlog_range: Set(3.0),
                action_schema: Set(ActionSchema::Continuous {
                    lower_bounds: vec![-1.0, 0.5, -0.25],
                    upper_bounds: vec![1.0, 2.0, 0.75],
                    units: vec!["m/s".into(), "\u{3bc}s".into(), "rad".into()],
                    preprocessing: "scale:2".into(),
                }),
            }])
            .unwrap(),
        ),
        (
            "mixed",
            ConfigInput::resolve_layers(&[ConfigInput {
                hidden: Set(6),
                groups: Set(3),
                classes: Set(4),
                feature: Set(5),
                obs_dim: Set(196),
                mixed: Set(Some(vec![
                    ObservationPart::State { dim: 4 },
                    ObservationPart::Pixels {
                        channels: 3,
                        height: 8,
                        width: 8,
                    },
                ])),
                ..ConfigInput::default()
            }])
            .unwrap(),
        ),
    ]
}

#[cfg(test)]
mod clear_tests {
    use super::*;
    use crate::config::{ConfigOrigin, FieldOperation};

    #[test]
    fn carry_identity_v1_matches_the_recorded_goldens() {
        let report = identity_fixtures()
            .into_iter()
            .map(|(name, config)| {
                let fields = config.semantic_fields();
                format!(
                    "{name} {} {:032x}\n",
                    fields.carry_json_v1(),
                    fields.carry_digest_v1()
                )
            })
            .collect::<String>();
        println!("{report}");
        assert_eq!(
            report,
            concat!(
                r#"defaults {"hidden":128,"groups":8,"classes":8,"feature":128,"obs_dim":4,"n_actions":2,"action_schema":"continuous:v1:2:ff7fffff:7f7fffff:ff7fffff:7f7fffff:756e69746c657373:756e69746c657373:6964656e74697479","pixel":null,"unimix":0,"reward":"scalar"} 3e5b6d925d68a70415a8063b3b5b7bce"#,
                "\n",
                r#"pixel-continuous-twohot {"hidden":6,"groups":3,"classes":4,"feature":5,"obs_dim":6,"n_actions":3,"action_schema":"continuous:v1:3:bf800000:3f800000:3f000000:40000000:be800000:3f400000:6d2f73:cebc73:726164:7363616c653a32","pixel":[2,1,3],"unimix":0.05,"reward":"categorical:5:40400000"} 4c1b7ac7a5446b337ea5d6e0563135dc"#,
                "\n",
                r#"mixed {"hidden":6,"groups":3,"classes":4,"feature":5,"obs_dim":196,"n_actions":2,"action_schema":"continuous:v1:2:ff7fffff:7f7fffff:ff7fffff:7f7fffff:756e69746c657373:756e69746c657373:6964656e74697479","pixel":null,"unimix":0,"mixed":[{"state":4},{"pixels":[3,8,8]}],"reward":"scalar"} 3e472ab7cc5f1c9a1d5130e345ea3306"#,
                "\n",
            )
        );
    }

    #[test]
    fn config_rejects_derived_width_and_parameter_size_overflow_before_build() {
        for field in [
            ConfigInput {
                hidden: Field::Set(usize::MAX),
                ..Default::default()
            },
            ConfigInput {
                groups: Field::Set(usize::MAX),
                classes: Field::Set(2),
                ..Default::default()
            },
            ConfigInput {
                feature: Field::Set(usize::MAX),
                ..Default::default()
            },
        ] {
            assert!(matches!(
                ConfigInput::resolve_layers(&[field]),
                Err(ConfigError::DimensionOverflow { .. })
            ));
        }
    }

    #[test]
    fn config_rejects_resource_excess_before_default_action_schema_allocation() {
        for input in [
            ConfigInput {
                n_actions: Field::Set(10_000_000),
                ..Default::default()
            },
            ConfigInput {
                obs_dim: Field::Set(10_000_000),
                ..Default::default()
            },
        ] {
            assert!(matches!(
                ConfigInput::resolve_layers(&[input]),
                Err(ConfigError::DimensionOverflow {
                    field: "model_parameters"
                })
            ));
        }
    }

    #[test]
    fn default_action_schema_allocation_counts_toward_resolution_ceiling() {
        let input = ConfigInput {
            hidden: Field::Set(1),
            groups: Field::Set(1),
            classes: Field::Set(1),
            feature: Field::Set(1),
            obs_dim: Field::Set(1),
            n_actions: Field::Set(40_000_000),
            ..Default::default()
        };
        assert!(matches!(
            ConfigInput::resolve_layers(&[input]),
            Err(ConfigError::DimensionOverflow {
                field: "model_parameters"
            })
        ));
    }

    #[test]
    fn explicit_action_schema_at_model_parameter_limit_is_allowed() {
        let max_parameters = MAX_MODEL_PARAMETER_ELEMENTS;
        let obs_dim = (max_parameters - 43) / 3;
        assert_eq!(3 * obs_dim + 43, max_parameters);

        let input = |obs_dim, action_schema| ConfigInput {
            hidden: Field::Set(1),
            groups: Field::Set(1),
            classes: Field::Set(1),
            feature: Field::Set(1),
            obs_dim: Field::Set(obs_dim),
            n_actions: Field::Set(1),
            action_schema,
            ..Default::default()
        };
        let schema = Field::Set(ActionSchema::DiscreteOneHot { cardinality: 1 });

        assert!(ConfigInput::resolve_layers(&[input(obs_dim, schema.clone())]).is_ok());
        for over_limit in [input(obs_dim, Field::Inherit), input(obs_dim + 1, schema)] {
            assert!(matches!(
                ConfigInput::resolve_layers(&[over_limit]),
                Err(ConfigError::DimensionOverflow {
                    field: "model_parameters"
                })
            ));
        }
    }

    #[test]
    fn default_config_keeps_its_action_schema() {
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        assert_eq!(config.action_dim(), 2);
        assert!(matches!(
            config.action_schema(),
            ActionSchema::Continuous {
                lower_bounds,
                upper_bounds,
                units,
                preprocessing,
            } if lower_bounds == &[f32::MIN; 2]
                && upper_bounds == &[f32::MAX; 2]
                && units == &["unitless", "unitless"]
                && preprocessing == "identity"
        ));
    }

    #[test]
    fn categorical_reward_config_rejects_unrepresentable_twohot_ingress() {
        for (bins, range, field) in [
            (2, f32::MAX, "reward_symlog_range"),
            (2, 89.0, "reward_symlog_range"),
            (
                crate::twohot::MAX_EXACT_BINS,
                f32::from_bits(1),
                "reward_symlog_range",
            ),
            (crate::twohot::MAX_EXACT_BINS + 1, 6.0, "reward_bins"),
        ] {
            let input = ConfigInput {
                reward_bins: Field::Set(bins),
                reward_symlog_range: Field::Set(range),
                ..Default::default()
            };
            assert!(
                matches!(
                    ConfigInput::resolve_layers(&[input]),
                    Err(ConfigError::Invalid { field: actual, .. }) if actual == field
                ),
                "bins={bins}, range={range}"
            );
        }

        let valid = ConfigInput {
            reward_bins: Field::Set(5),
            reward_symlog_range: Field::Set(6.0),
            ..Default::default()
        };
        assert!(ConfigInput::resolve_layers(&[valid]).is_ok());

        let two_bin_range = 3.0;
        assert_ne!(two_bin_range, DynamicsConfig::default().reward_symlog_range);
        let two_bin = ConfigInput {
            reward_bins: Field::Set(2),
            reward_symlog_range: Field::Set(two_bin_range),
            ..Default::default()
        };
        assert!(ConfigInput::resolve_layers(&[two_bin]).is_ok());
    }

    #[test]
    fn action_schema_defaults_to_identity_real_vector_and_checks_width() {
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        assert!(matches!(
            config.action_schema(),
            ActionSchema::Continuous { preprocessing, .. } if preprocessing == "identity"
        ));
        let mismatch = ConfigInput {
            action_schema: Field::Set(ActionSchema::DiscreteOneHot { cardinality: 3 }),
            ..Default::default()
        };
        assert!(matches!(
            ConfigInput::resolve_layers(&[mismatch]),
            Err(ConfigError::Invalid {
                field: "action_schema",
                ..
            })
        ));
    }

    #[test]
    fn clearing_the_optional_pixel_field_resolves_to_none() {
        let set = ConfigInput {
            obs_dim: Field::Set(12),
            pixel: Field::Set(Some((3, 2, 2))),
            ..Default::default()
        };
        let clear = ConfigInput {
            pixel: Field::Clear,
            ..Default::default()
        };
        let resolved = ConfigInput::resolve_layers(&[set, clear]).unwrap();
        assert_eq!(resolved.raw.pixel, None);
        let report = resolved.resolution_report();
        assert_eq!(report.operation("pixel"), Some(FieldOperation::Clear));
        assert_eq!(report.origin("pixel"), Some(ConfigOrigin::Layer(1)));
    }

    #[test]
    fn clearing_any_required_field_returns_named_structured_error() {
        let cases = [
            (
                "hidden",
                ConfigInput {
                    hidden: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "groups",
                ConfigInput {
                    groups: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "classes",
                ConfigInput {
                    classes: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "feature",
                ConfigInput {
                    feature: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "obs_dim",
                ConfigInput {
                    obs_dim: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "n_actions",
                ConfigInput {
                    n_actions: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "unimix",
                ConfigInput {
                    unimix: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "reward_bins",
                ConfigInput {
                    reward_bins: Field::Clear,
                    ..Default::default()
                },
            ),
            (
                "reward_symlog_range",
                ConfigInput {
                    reward_symlog_range: Field::Clear,
                    ..Default::default()
                },
            ),
        ];
        for (field, input) in cases {
            assert!(
                matches!(ConfigInput::resolve_layers(&[input]), Err(ConfigError::ClearRequired { field: actual }) if actual == field)
            );
        }
    }
}

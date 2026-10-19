use crate::config::{ConfigOrigin, Field, FieldOperation, ResolutionEntry, ResolutionReport};
use crate::{
    data::{ActionSchema, TransitionBatchInput, ValidatedBatch},
    dynamics::{compat::DynamicsConfig, losses::Objective},
    error::ConfigError,
};

pub const DYNAMICS_DEFAULTS_VERSION: &str = "dynamics-defaults-v1";

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfigInput {
    pub hidden: Field<usize>,
    pub groups: Field<usize>,
    pub classes: Field<usize>,
    pub feature: Field<usize>,
    pub obs_dim: Field<usize>,
    pub n_actions: Field<usize>,
    pub pixel: Field<Option<(usize, usize, usize)>>,
    pub unimix: Field<f32>,
    pub reward_bins: Field<usize>,
    pub reward_symlog_range: Field<f32>,
    pub action_schema: Field<ActionSchema>,
}

#[derive(Clone, Debug)]
pub(crate) struct RequestedConfig {
    raw: DynamicsConfig,
    report: ResolutionReport,
    action_schema: Option<ActionSchema>,
}

#[derive(Clone, Debug)]
pub struct ResolvedConfig {
    pub(crate) raw: DynamicsConfig,
    report: ResolutionReport,
    latent_dim: usize,
    action_schema: ActionSchema,
}

impl ConfigInput {
    pub fn resolve_layers(layers: &[ConfigInput]) -> Result<ResolvedConfig, ConfigError> {
        let defaults = DynamicsConfig::default();
        let mut raw = defaults.clone();
        let names = [
            "hidden",
            "groups",
            "classes",
            "feature",
            "obs_dim",
            "n_actions",
            "pixel",
            "unimix",
            "reward_bins",
            "reward_symlog_range",
            "action_schema",
        ];
        let mut entries = names
            .iter()
            .map(|name| ResolutionEntry::new(name, FieldOperation::Default, ConfigOrigin::Default))
            .collect::<Vec<_>>();
        // `required` fields reject `Clear`; `optional` fields (`Option<T>`) clear to `None`.
        // Each match is exhaustive inside the defining crate: a new variant fails to compile here.
        macro_rules! apply {
            ($field:ident, $default:expr, $index:expr, required) => {
                for (i, layer) in layers.iter().enumerate() {
                    match &layer.$field {
                        Field::Inherit => {}
                        Field::Set(value) => {
                            raw.$field = value.clone();
                            entries[$index].record(FieldOperation::Set, ConfigOrigin::Layer(i));
                        }
                        Field::ResetDefault => {
                            raw.$field = $default.clone();
                            entries[$index]
                                .record(FieldOperation::ResetDefault, ConfigOrigin::Layer(i));
                        }
                        Field::Clear => {
                            return Err(ConfigError::ClearRequired {
                                field: stringify!($field),
                            });
                        }
                    }
                }
            };
            ($field:ident, $default:expr, $index:expr, optional) => {
                for (i, layer) in layers.iter().enumerate() {
                    match &layer.$field {
                        Field::Inherit => {}
                        Field::Set(value) => {
                            raw.$field = value.clone();
                            entries[$index].record(FieldOperation::Set, ConfigOrigin::Layer(i));
                        }
                        Field::ResetDefault => {
                            raw.$field = $default.clone();
                            entries[$index]
                                .record(FieldOperation::ResetDefault, ConfigOrigin::Layer(i));
                        }
                        Field::Clear => {
                            raw.$field = None;
                            entries[$index].record(FieldOperation::Clear, ConfigOrigin::Layer(i));
                        }
                    }
                }
            };
        }
        apply!(hidden, defaults.hidden, 0, required);
        apply!(groups, defaults.groups, 1, required);
        apply!(classes, defaults.classes, 2, required);
        apply!(feature, defaults.feature, 3, required);
        apply!(obs_dim, defaults.obs_dim, 4, required);
        apply!(n_actions, defaults.n_actions, 5, required);
        apply!(pixel, defaults.pixel, 6, optional);
        apply!(unimix, defaults.unimix, 7, required);
        apply!(reward_bins, defaults.reward_bins, 8, required);
        apply!(
            reward_symlog_range,
            defaults.reward_symlog_range,
            9,
            required
        );
        let mut action_schema = None;
        for (i, layer) in layers.iter().enumerate() {
            match &layer.action_schema {
                Field::Inherit => {}
                Field::Set(value) => {
                    action_schema = Some(value.clone());
                    entries[10].record(FieldOperation::Set, ConfigOrigin::Layer(i));
                }
                Field::ResetDefault => {
                    action_schema = None;
                    entries[10].record(FieldOperation::ResetDefault, ConfigOrigin::Layer(i));
                }
                Field::Clear => {
                    return Err(ConfigError::ClearRequired {
                        field: "action_schema",
                    });
                }
            }
        }
        RequestedConfig {
            raw,
            report: ResolutionReport::new(entries, DYNAMICS_DEFAULTS_VERSION),
            action_schema,
        }
        .validate()
    }
}

impl RequestedConfig {
    fn validate(self) -> Result<ResolvedConfig, ConfigError> {
        let c = &self.raw;
        for (field, value) in [
            ("hidden", c.hidden),
            ("groups", c.groups),
            ("classes", c.classes),
            ("feature", c.feature),
            ("obs_dim", c.obs_dim),
            ("n_actions", c.n_actions),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid {
                    field,
                    reason: "must be greater than zero",
                });
            }
        }
        if !c.unimix.is_finite() || !(0.0..1.0).contains(&c.unimix) {
            return Err(ConfigError::Invalid {
                field: "unimix",
                reason: "must be finite and in [0, 1)",
            });
        }
        let latent_dim = c
            .groups
            .checked_mul(c.classes)
            .ok_or(ConfigError::DimensionOverflow {
                field: "latent_dim",
            })?;
        let transition_input =
            latent_dim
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
        let decoder_input =
            c.hidden
                .checked_add(latent_dim)
                .ok_or(ConfigError::DimensionOverflow {
                    field: "decoder_input",
                })?;
        let model_parameter_count = parameter_count(
            c,
            latent_dim,
            transition_input,
            gru_input,
            posterior_input,
            decoder_input,
        )?;
        model_parameter_count
            .checked_mul(std::mem::size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(ConfigError::DimensionOverflow {
                field: "model_parameters",
            })?;
        if let Some((channels, height, width)) = c.pixel {
            let pixels = channels
                .checked_mul(height)
                .and_then(|x| x.checked_mul(width))
                .ok_or(ConfigError::DimensionOverflow { field: "pixel" })?;
            if channels == 0 || height == 0 || width == 0 || pixels != c.obs_dim {
                return Err(ConfigError::Invalid {
                    field: "pixel",
                    reason: "must have positive dimensions whose product equals obs_dim",
                });
            }
        }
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
        let action_schema = self
            .action_schema
            .unwrap_or_else(|| ActionSchema::Continuous {
                lower_bounds: vec![f32::MIN; c.n_actions],
                upper_bounds: vec![f32::MAX; c.n_actions],
                units: vec!["unitless".to_owned(); c.n_actions],
                preprocessing: "identity".to_owned(),
            });
        if action_schema.width() != c.n_actions {
            return Err(ConfigError::Invalid {
                field: "action_schema",
                reason: "schema width must equal n_actions",
            });
        }
        if let ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            units,
            preprocessing,
        } = &action_schema
            && (lower_bounds.len() != c.n_actions
                || upper_bounds.len() != c.n_actions
                || units.len() != c.n_actions
                || lower_bounds
                    .iter()
                    .chain(upper_bounds)
                    .any(|bound| !bound.is_finite())
                || lower_bounds
                    .iter()
                    .zip(upper_bounds)
                    .any(|(lower, upper)| lower > upper)
                || units.iter().any(|unit| unit.trim().is_empty())
                || preprocessing.trim().is_empty())
        {
            return Err(ConfigError::Invalid {
                field: "action_schema",
                reason: "continuous schema bounds, units, and preprocessing must be valid",
            });
        }
        Ok(ResolvedConfig {
            raw: self.raw,
            report: self.report,
            latent_dim,
            action_schema,
        })
    }
}

fn parameter_count(
    c: &DynamicsConfig,
    latent: usize,
    transition_input: usize,
    gru_input: usize,
    posterior_input: usize,
    decoder_input: usize,
) -> Result<usize, ConfigError> {
    let (mut total, pixel_features) = match c.pixel {
        Some((channels, height, width)) => {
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
        None => (0, None),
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

    match pixel_features {
        Some(conv_features) => {
            add_linear(conv_features, c.feature, c.feature)?;
        }
        None => add_linear(c.obs_dim, c.feature, c.feature)?,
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
    pub fn validate_batch(
        &self,
        input: TransitionBatchInput,
    ) -> Result<ValidatedBatch, crate::error::DataError> {
        let batch = ValidatedBatch::try_from(input)?;
        for (field, expected, actual) in [
            ("observations", self.obs_dim(), batch.obs_dim()),
            ("actions", self.action_dim(), batch.action_dim()),
        ] {
            if expected != actual {
                return Err(crate::error::DataError::Shape {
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
    pub fn hidden(&self) -> usize {
        self.raw.hidden
    }
    pub fn obs_dim(&self) -> usize {
        self.raw.obs_dim
    }
    pub fn action_dim(&self) -> usize {
        self.raw.n_actions
    }
    pub fn feature_dim(&self) -> usize {
        self.raw.feature
    }
    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }
    pub fn resolution_report(&self) -> &ResolutionReport {
        &self.report
    }
    pub fn action_schema(&self) -> &ActionSchema {
        &self.action_schema
    }

    /// The model-semantic fields (topology, schemas, sampling semantics and output meaning) that
    /// the carry and manifest identities encode.
    pub(crate) fn semantic_fields(&self) -> super::identity::SemanticFields<'_> {
        let c = &self.raw;
        super::identity::SemanticFields {
            hidden: c.hidden,
            groups: c.groups,
            classes: c.classes,
            feature: c.feature,
            obs_dim: c.obs_dim,
            n_actions: c.n_actions,
            action_schema: &self.action_schema,
            pixel: c.pixel,
            unimix: c.unimix,
            reward_bins: c.reward_bins,
            reward_symlog_range: c.reward_symlog_range,
        }
    }
}

/// Configurations whose v1 carry and manifest identities are pinned as goldens: the defaults, and
/// one that sets every model-semantic field away from them.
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
                obs_dim: Set(4),
                n_actions: Set(2),
                pixel: Set(Some((1, 2, 2))),
                unimix: Set(0.05),
                reward_bins: Set(5),
                reward_symlog_range: Set(3.0),
                action_schema: Set(ActionSchema::Continuous {
                    lower_bounds: vec![-1.0, 0.5],
                    upper_bounds: vec![1.0, 2.0],
                    units: vec!["m/s".into(), "\u{3bc}s".into()],
                    preprocessing: "scale:2".into(),
                }),
            }])
            .unwrap(),
        ),
    ]
}

#[cfg(test)]
mod clear_tests {
    use super::*;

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
                r#"pixel-continuous-twohot {"hidden":6,"groups":3,"classes":4,"feature":5,"obs_dim":4,"n_actions":2,"action_schema":"continuous:v1:2:bf800000:3f800000:3f000000:40000000:6d2f73:cebc73:7363616c653a32","pixel":[1,2,2],"unimix":0.05,"reward":"categorical:5:40400000"} c386e9c04db7571a48b599875f0c48a2"#,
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

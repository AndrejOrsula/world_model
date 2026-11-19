//! model-specific snapshot DTOs, strict codecs, and checkpoint validation.

#[cfg(all(feature = "training", feature = "checkpoint"))]
use std::collections::BTreeSet;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use std::collections::HashSet;

#[cfg(feature = "checkpoint")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "checkpoint")]
use sha2::{Digest, Sha256};

#[cfg(feature = "checkpoint")]
use super::identity::SemanticFields;
#[cfg(feature = "checkpoint")]
use crate::config::Field;
#[cfg(feature = "checkpoint")]
use crate::config::ObservationPart;
#[cfg(feature = "checkpoint")]
use crate::data::ActionSchema;
#[cfg(feature = "checkpoint")]
use crate::dynamics::ConfigInput;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::dynamics::NoiseKey;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::dynamics::Recipe;
#[cfg(feature = "checkpoint")]
use crate::dynamics::ResolvedConfig;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::dynamics::StreamId;
#[cfg(feature = "checkpoint")]
use crate::error::ConfigError;
use crate::error::SnapshotError;
#[cfg(feature = "checkpoint")]
use crate::internal::codec;
#[cfg(feature = "checkpoint")]
pub(crate) use crate::internal::codec::ProducerInput;
#[cfg(all(test, feature = "checkpoint", feature = "flex"))]
use crate::internal::codec::WEIGHT_PARSES;
#[cfg(feature = "checkpoint")]
use crate::internal::codec::{
    ActionSchemaV1, ActionV1, ObservationPartV1, ObservationV1, Producer, WeightSpec,
};
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::codec::{MAX_JSON_EXACT_INTEGER, MAX_TENSOR_COUNT};
#[cfg(feature = "checkpoint")]
use crate::snapshot::ACCEPTED_INFERENCE_PRODUCERS;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::snapshot::BURN_VERSION;
use crate::snapshot::{Checkpoint, SnapshotLimits};
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::snapshot::{RngSnapshot, StreamCursor, TrainerCheckpoint, TrainerStream};

const INFERENCE_FORMAT: &str = "world_model.inference";
#[cfg(all(feature = "training", feature = "checkpoint"))]
const TRAINER_FORMAT: &str = "world_model.trainer";
const FORMAT_VERSION: u32 = 1;
#[cfg(feature = "checkpoint")]
impl Checkpoint {
    pub(crate) fn into_weights(self) -> Vec<u8> {
        self.weights
    }
    /// The JSON manifest: format, weight revision, resolved architecture, observation and
    /// action schemas, weight tensor specs, the weights' SHA-256 and the producer.
    pub fn manifest_json(&self) -> &str {
        &self.manifest
    }
    /// The `SafeTensors` weights payload whose tensor metadata and SHA-256 the manifest records.
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }
    /// Validates and constructs an inference checkpoint using [`SnapshotLimits::default`].
    ///
    /// Validation checks the manifest, `SafeTensors` payload, tensor metadata, and payload digest.
    /// Returns [`SnapshotError`] for malformed or unsupported data, mismatched metadata or digest,
    /// and configured or format safety limits, including the default weights byte limit.
    pub fn from_parts(manifest: String, weights: Vec<u8>) -> Result<Self, SnapshotError> {
        Self::from_parts_with_limits(manifest, weights, SnapshotLimits::default())
    }
    /// Validates and constructs an inference checkpoint with caller-supplied limits.
    ///
    /// Validation checks the manifest, `SafeTensors` payload, tensor metadata, and payload digest.
    /// Returns [`SnapshotError`] for malformed or unsupported data, mismatched metadata or digest,
    /// and configured or format safety limits. `limits.max_weights_bytes` bounds the weights
    /// payload; the manifest and tensor structure also have format-defined limits.
    pub fn from_parts_with_limits(
        manifest: String,
        weights: Vec<u8>,
        limits: SnapshotLimits,
    ) -> Result<Self, SnapshotError> {
        parse_inference_manifest(&manifest, &weights, limits)?;
        Ok(Self { manifest, weights })
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl TrainerCheckpoint {
    /// The JSON manifest, bound to its inference checkpoint by that manifest's SHA-256 and the
    /// weight revision; it also records the recipe, optimizer payload metadata, fit steps and
    /// optional keyed RNG state.
    pub fn manifest_json(&self) -> &str {
        &self.manifest
    }
    /// The serialized optimizer record, whose length and SHA-256 the manifest records.
    pub fn optimizer_bytes(&self) -> &[u8] {
        &self.optimizer
    }
    pub(crate) fn into_parts(self) -> (String, Vec<u8>) {
        (self.manifest, self.optimizer)
    }
    /// Validates and constructs a trainer checkpoint using the supplied limits.
    ///
    /// Validation checks the manifest, optimizer payload length and digest, and supported trainer
    /// format metadata. Returns [`SnapshotError`] for malformed or unsupported data, a payload
    /// mismatch, or a configured safety limit. `limits.max_optimizer_bytes` bounds the optimizer
    /// payload; the manifest also has a format-defined size limit.
    pub fn from_parts(
        manifest: String,
        optimizer: Vec<u8>,
        limits: SnapshotLimits,
    ) -> Result<Self, SnapshotError> {
        parse_trainer_manifest(&manifest, &optimizer, limits)?;
        Ok(Self {
            manifest,
            optimizer,
        })
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
pub(crate) fn validate_trainer_pair(
    inference: &Checkpoint,
    trainer_manifest: &str,
    optimizer: &[u8],
    recipe: &Recipe,
    limits: SnapshotLimits,
) -> Result<(u64, Option<RngSnapshot>, Vec<String>), SnapshotError> {
    let inference_dto =
        parse_inference_manifest(inference.manifest_json(), inference.weights(), limits)?;
    let trainer = parse_trainer_manifest(trainer_manifest, optimizer, limits)?;
    if trainer.inference_manifest_sha256 != codec::digest(inference.manifest_json().as_bytes())
        || trainer.model_revision != inference_dto.model_revision
    {
        return Err(SnapshotError::ConfigMismatch);
    }
    let expected = recipe_v1(recipe);
    let expected_bytes = serde_json::to_vec(&RecipeCanonicalV1::from(&expected))?;
    if codec::hex(&Sha256::digest(expected_bytes)) != trainer.recipe.recipe_identity {
        return Err(SnapshotError::RecipeMismatch);
    }
    Ok((
        trainer.progress.fit_steps,
        trainer.rng.map(RngSnapshotV1::into_domain).transpose()?,
        trainer.optimizer.parameter_paths,
    ))
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigV1 {
    defaults_version: String,
    hidden: usize,
    groups: usize,
    classes: usize,
    feature: usize,
    obs_dim: usize,
    n_actions: usize,
    action_schema: ActionSchemaV1,
    #[serde(deserialize_with = "codec::required_option")]
    pixel: Option<(usize, usize, usize)>,
    /// Omitted for the vector and pixel encoders, so their manifests keep their bytes; when
    /// present it must be a non-empty array (`null` is rejected: one canonical form).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "codec::present_option"
    )]
    mixed: Option<Vec<ObservationPartV1>>,
    unimix: f32,
    reward_bins: usize,
    reward_symlog_range: f32,
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InferenceManifestV1 {
    format: String,
    format_version: u32,
    pub(crate) model_revision: String,
    pub(crate) architecture: ArchitectureV1,
    pub(crate) observation: ObservationV1,
    pub(crate) action: ActionV1,
    weights: Vec<WeightSpec>,
    weights_sha256: String,
    producer: Producer,
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ArchitectureV1 {
    family: String,
    pub(crate) semantic_identity: String,
    pub(crate) resolved_config: ConfigV1,
    output_meaning: String,
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrainerManifestV1 {
    format: String,
    format_version: u32,
    inference_manifest_sha256: String,
    model_revision: String,
    recipe: RecipeV1,
    optimizer: OptimizerV1,
    progress: ProgressV1,
    #[serde(skip_serializing_if = "Option::is_none")]
    rng: Option<RngSnapshotV1>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct RecipeV1 {
    name: String,
    version: u32,
    recipe_identity: String,
    objective: ObjectiveV1,
    reconstruction_weight: f32,
    learning_rate: f64,
    optimizer: AdamConfigV1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct RecipeCanonicalV1 {
    name: String,
    version: u32,
    objective: ObjectiveV1,
    reconstruction_weight: f32,
    learning_rate: f64,
    optimizer: AdamConfigV1,
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl From<&RecipeV1> for RecipeCanonicalV1 {
    fn from(recipe: &RecipeV1) -> Self {
        Self {
            name: recipe.name.clone(),
            version: recipe.version,
            objective: recipe.objective.clone(),
            reconstruction_weight: recipe.reconstruction_weight,
            learning_rate: recipe.learning_rate,
            optimizer: recipe.optimizer.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct ObjectiveV1 {
    free_bits: f64,
    kl_balance: f64,
    kl_scale: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct AdamConfigV1 {
    id: String,
    version: u32,
    beta_1: f64,
    beta_2: f64,
    epsilon: f64,
    amsgrad: bool,
    #[serde(deserialize_with = "codec::required_option")]
    weight_decay: Option<f64>,
    #[serde(deserialize_with = "codec::required_option")]
    grad_clipping: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct OptimizerV1 {
    codec: String,
    burn_version: String,
    len: usize,
    sha256: String,
    parameter_paths: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct ProgressV1 {
    fit_steps: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct RngSnapshotV1 {
    algorithm_id: String,
    algorithm_version: u32,
    transform_version: u32,
    key: String,
    streams: Vec<RngStreamV1>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
struct RngStreamV1 {
    stream: String,
    stream_id: String,
    next_counter: u64,
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl RngStreamV1 {
    fn from_cursor(cursor: &StreamCursor) -> Self {
        Self {
            stream: cursor.stream.wire_name().into(),
            stream_id: format!("{:016x}", cursor.id.get()),
            next_counter: cursor.next_counter,
        }
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl RngSnapshot {
    /// Pair `key` with the cursors of the streams drawn from it, keeping their order.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::DuplicateRngStream`] when two cursors name the same stream.
    pub fn try_new(key: NoiseKey, streams: Vec<StreamCursor>) -> Result<Self, SnapshotError> {
        let mut seen = HashSet::new();
        for cursor in &streams {
            if !seen.insert(cursor.stream) {
                return Err(SnapshotError::DuplicateRngStream {
                    stream: cursor.stream,
                });
            }
        }
        Ok(Self { key, streams })
    }
    /// The key shared by every stream; the manifest stores its seed as 16 hex digits.
    pub const fn key(&self) -> NoiseKey {
        self.key
    }
    /// The cursors in the order given to [`Self::try_new`], each naming a distinct stream.
    pub fn streams(&self) -> &[StreamCursor] {
        &self.streams
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl StreamCursor {
    /// Unvalidated; [`RngSnapshot::try_new`] rejects two cursors for the same `stream`.
    pub const fn new(stream: TrainerStream, id: StreamId, next_counter: u64) -> Self {
        Self {
            stream,
            id,
            next_counter,
        }
    }
    /// The trainer stream this cursor positions, unique within one [`RngSnapshot`].
    pub const fn stream(&self) -> TrainerStream {
        self.stream
    }
    pub const fn id(&self) -> StreamId {
        self.id
    }
    pub const fn next_counter(&self) -> u64 {
        self.next_counter
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl TrainerStream {
    const fn wire_name(self) -> &'static str {
        match self {
            Self::Minibatch => "minibatch",
        }
    }

    fn parse_wire_name(name: &str) -> Result<Self, SnapshotError> {
        match name {
            "minibatch" => Ok(Self::Minibatch),
            _ => Err(SnapshotError::Manifest {
                reason: "unknown RNG stream".into(),
            }),
        }
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
impl RngSnapshotV1 {
    fn from_domain(snapshot: &RngSnapshot) -> Self {
        Self {
            algorithm_id: "philox4x32-10".into(),
            algorithm_version: 1,
            transform_version: 1,
            key: format!("{:016x}", snapshot.key.seed()),
            streams: snapshot
                .streams
                .iter()
                .map(RngStreamV1::from_cursor)
                .collect(),
        }
    }

    fn into_domain(self) -> Result<RngSnapshot, SnapshotError> {
        let key = parse_hex_u64(&self.key).map(NoiseKey::new)?;
        let streams = self
            .streams
            .into_iter()
            .map(|stream| {
                Ok(StreamCursor::new(
                    TrainerStream::parse_wire_name(&stream.stream)?,
                    StreamId::new(parse_hex_u64(&stream.stream_id)?),
                    stream.next_counter,
                ))
            })
            .collect::<Result<Vec<_>, SnapshotError>>()?;
        RngSnapshot::try_new(key, streams)
    }
}

#[cfg(feature = "checkpoint")]
pub(crate) fn config_v1(config: &ResolvedConfig) -> ConfigV1 {
    let raw = &config.raw;
    ConfigV1 {
        defaults_version: crate::dynamics::DYNAMICS_DEFAULTS_VERSION.into(),
        hidden: raw.hidden,
        groups: raw.groups,
        classes: raw.classes,
        feature: raw.feature,
        obs_dim: raw.obs_dim,
        n_actions: raw.n_actions,
        action_schema: config.action_schema().into(),
        pixel: raw.pixel,
        mixed: raw
            .mixed
            .as_ref()
            .map(|parts| parts.iter().map(ObservationPartV1::from).collect()),
        unimix: raw.unimix,
        reward_bins: raw.reward_bins,
        reward_symlog_range: raw.reward_symlog_range,
    }
}

/// Lowercase hexadecimal SHA-256 of the manifest identity of `config`
/// ([`SemanticFields::manifest_json_v1`](super::identity::SemanticFields::manifest_json_v1)).
#[cfg(feature = "checkpoint")]
pub(crate) fn semantic_identity(config: &ConfigV1) -> String {
    let action_schema = ActionSchema::from(&config.action_schema);
    let mixed = config
        .mixed
        .as_ref()
        .map(|parts| parts.iter().map(ObservationPart::from).collect::<Vec<_>>());
    let fields = SemanticFields {
        hidden: config.hidden,
        groups: config.groups,
        classes: config.classes,
        feature: config.feature,
        obs_dim: config.obs_dim,
        n_actions: config.n_actions,
        action_schema: &action_schema,
        pixel: config.pixel,
        mixed: mixed.as_deref(),
        unimix: config.unimix,
        reward_bins: config.reward_bins,
        reward_symlog_range: config.reward_symlog_range,
    };
    codec::hex(&Sha256::digest(fields.manifest_json_v1().as_bytes()))
}

/// The inference checkpoint of a model's freshly serialized `weights`. The payload is parsed and
/// checked once, under the default limits, and the manifest is encoded from that parse; the
/// manifest then gets every check of [`Checkpoint::from_parts`] except the payload comparisons,
/// which hold by construction, so the payload is not parsed again. Public ingestion through
/// `from_parts` keeps the full validation.
#[cfg(feature = "checkpoint")]
pub(crate) fn inference_checkpoint(
    revision: u128,
    config: &ResolvedConfig,
    weights: Vec<u8>,
    producer: ProducerInput,
) -> Result<Checkpoint, SnapshotError> {
    let specs = codec::f32_weight_specs(codec::validate_weights(
        &weights,
        SnapshotLimits::default(),
    )?)?;
    let manifest =
        encode_inference_manifest(revision, config, specs, codec::digest(&weights), producer)?;
    parse_inference_metadata(&manifest)?;
    Ok(Checkpoint { manifest, weights })
}

/// Encode the inference manifest of a payload whose name-sorted F32 tensor `specs` and SHA-256
/// `weights_sha256` the caller took from one checked parse.
#[cfg(feature = "checkpoint")]
fn encode_inference_manifest(
    revision: u128,
    config: &ResolvedConfig,
    specs: Vec<WeightSpec>,
    weights_sha256: String,
    producer: ProducerInput,
) -> Result<String, SnapshotError> {
    let resolved_config = config_v1(config);
    let mut producer_features = producer.features;
    producer_features.sort();
    let dto = InferenceManifestV1 {
        format: INFERENCE_FORMAT.into(),
        format_version: FORMAT_VERSION,
        model_revision: format!("{revision:032x}"),
        architecture: ArchitectureV1 {
            family: "dynamics".into(),
            semantic_identity: semantic_identity(&resolved_config),
            resolved_config,
            output_meaning: "categorical latent, reconstructed observation".into(),
        },
        observation: ObservationV1 {
            dim: config.obs_dim(),
            dtype: "F32".into(),
            preprocessing: "identity".into(),
        },
        action: ActionV1 {
            dim: config.action_dim(),
            dtype: "F32".into(),
            encoding: "real_vector".into(),
        },
        weights: specs,
        weights_sha256,
        producer: Producer {
            package_version: producer.package_version,
            burn_version: producer.burn_version,
            features: producer_features,
            backend_device: producer.backend_device,
        },
    };
    let text = serde_json::to_string(&dto)?;
    codec::validate_manifest_size(&text)?;
    Ok(text)
}

#[cfg(feature = "checkpoint")]
pub(crate) fn parse_inference_manifest(
    text: &str,
    weights: &[u8],
    limits: SnapshotLimits,
) -> Result<InferenceManifestV1, SnapshotError> {
    let dto = parse_inference_metadata(text)?;
    let specs = codec::validate_weights(weights, limits)?;
    if codec::digest(weights) != dto.weights_sha256 {
        return Err(SnapshotError::Digest);
    }
    if dto.weights != codec::f32_weight_specs(specs)? {
        return Err(SnapshotError::Weights {
            reason: "manifest tensor metadata does not match payload",
        });
    }
    Ok(dto)
}

/// Every check of [`parse_inference_manifest`] that does not read the weight payload.
#[cfg(feature = "checkpoint")]
fn parse_inference_metadata(text: &str) -> Result<InferenceManifestV1, SnapshotError> {
    codec::validate_manifest_size(text)?;
    let dto: InferenceManifestV1 = codec::parse_json(text)?;
    if dto.format != INFERENCE_FORMAT {
        return Err(SnapshotError::Manifest {
            reason: "unknown inference format".into(),
        });
    }
    if dto.format_version != FORMAT_VERSION {
        return Err(SnapshotError::Version(dto.format_version));
    }
    codec::validate_hex(&dto.model_revision, 32)?;
    codec::validate_hex(&dto.architecture.semantic_identity, 64)?;
    codec::validate_hex(&dto.weights_sha256, 64)?;
    if dto.architecture.family != "dynamics"
        || dto.architecture.output_meaning != "categorical latent, reconstructed observation"
        || dto.observation.dtype != "F32"
        || dto.observation.preprocessing != "identity"
        || dto.action.dtype != "F32"
        || dto.action.encoding != "real_vector"
        || dto.producer.package_version.is_empty()
        || !ACCEPTED_INFERENCE_PRODUCERS.contains(&dto.producer.burn_version.as_str())
        || dto.producer.backend_device.is_empty()
    {
        return Err(SnapshotError::Manifest {
            reason: "invalid inference metadata or enum value".into(),
        });
    }
    validate_config_v1(&dto.architecture.resolved_config)?;
    if !codec::is_json_exact_integer(dto.observation.dim)
        || !codec::is_json_exact_integer(dto.action.dim)
    {
        return Err(SnapshotError::Manifest {
            reason: "JSON dimensions must be below 2^53".into(),
        });
    }
    if dto.architecture.resolved_config.obs_dim != dto.observation.dim
        || dto.architecture.resolved_config.n_actions != dto.action.dim
        || semantic_identity(&dto.architecture.resolved_config)
            != dto.architecture.semantic_identity
    {
        return Err(SnapshotError::ConfigMismatch);
    }
    let mut features = dto.producer.features.clone();
    features.sort();
    if features != dto.producer.features
        || dto
            .producer
            .features
            .windows(2)
            .any(|pair| pair[0] == pair[1])
    {
        return Err(SnapshotError::Manifest {
            reason: "producer features must be sorted".into(),
        });
    }
    Ok(dto)
}

/// Validate a manifest's resolved configuration. Only the wire checks live here: the defaults
/// version and the JSON exact-integer bound on every integer field.
/// [`ConfigInput::resolve_layers`](crate::dynamics::ConfigInput::resolve_layers) is the single
/// semantic validator; its action-schema, pixel and mixed rejections keep their manifest reasons.
#[cfg(feature = "checkpoint")]
fn validate_config_v1(config: &ConfigV1) -> Result<(), SnapshotError> {
    let integers = [
        config.hidden,
        config.groups,
        config.classes,
        config.feature,
        config.obs_dim,
        config.n_actions,
        config.reward_bins,
    ];
    if config.defaults_version != crate::dynamics::DYNAMICS_DEFAULTS_VERSION
        || integers
            .iter()
            .any(|value| !codec::is_json_exact_integer(*value))
    {
        return Err(SnapshotError::Manifest {
            reason: "invalid or unsupported resolved config".into(),
        });
    }
    if let Some((channels, height, width)) = config.pixel
        && [channels, height, width]
            .iter()
            .any(|value| !codec::is_json_exact_integer(*value))
    {
        return Err(SnapshotError::Manifest {
            reason: "invalid pixel dimensions".into(),
        });
    }
    if config.mixed.as_ref().is_some_and(|parts| {
        parts
            .iter()
            .flat_map(|part| part.integers())
            .any(|value| !codec::is_json_exact_integer(value))
    }) {
        return Err(SnapshotError::Manifest {
            reason: "invalid mixed components".into(),
        });
    }
    let action_schema = ActionSchema::from(&config.action_schema);
    ConfigInput::resolve_layers(&[ConfigInput {
        hidden: Field::Set(config.hidden),
        groups: Field::Set(config.groups),
        classes: Field::Set(config.classes),
        feature: Field::Set(config.feature),
        obs_dim: Field::Set(config.obs_dim),
        n_actions: Field::Set(config.n_actions),
        action_schema: Field::Set(action_schema),
        pixel: Field::Set(config.pixel),
        mixed: Field::Set(
            config
                .mixed
                .as_ref()
                .map(|parts| parts.iter().map(ObservationPart::from).collect()),
        ),
        unimix: Field::Set(config.unimix),
        reward_bins: Field::Set(config.reward_bins),
        reward_symlog_range: Field::Set(config.reward_symlog_range),
    }])
    .map_err(|error| {
        let reason = match error {
            ConfigError::Invalid {
                field: "action_schema",
                ..
            } => "invalid action schema",
            ConfigError::Invalid { field: "pixel", .. }
            | ConfigError::DimensionOverflow { field: "pixel" } => "invalid pixel dimensions",
            ConfigError::Invalid { field: "mixed", .. }
            | ConfigError::DimensionOverflow { field: "mixed" } => "invalid mixed components",
            _ => "invalid or unsupported resolved config",
        };
        SnapshotError::Manifest {
            reason: reason.into(),
        }
    })?;
    Ok(())
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
pub(crate) fn encode_trainer_manifest(
    inference: &str,
    revision: u128,
    recipe: &Recipe,
    optimizer: &[u8],
    parameter_paths: &[String],
    fit_steps: u64,
    rng: Option<&RngSnapshot>,
) -> Result<String, SnapshotError> {
    if fit_steps > MAX_JSON_EXACT_INTEGER {
        return Err(SnapshotError::Manifest {
            reason: "fit_steps must be below 2^53".into(),
        });
    }
    validate_optimizer_paths(parameter_paths, fit_steps)?;
    let recipe_dto = recipe_v1(recipe);
    validate_recipe(&recipe_dto)?;
    let recipe_json = serde_json::to_vec(&RecipeCanonicalV1::from(&recipe_dto))?;
    let dto = TrainerManifestV1 {
        format: TRAINER_FORMAT.into(),
        format_version: FORMAT_VERSION,
        inference_manifest_sha256: codec::digest(inference.as_bytes()),
        model_revision: format!("{revision:032x}"),
        recipe: RecipeV1 {
            recipe_identity: codec::hex(&Sha256::digest(recipe_json)),
            ..recipe_dto
        },
        optimizer: OptimizerV1 {
            codec: "burnpack".into(),
            burn_version: BURN_VERSION.into(),
            len: optimizer.len(),
            sha256: codec::digest(optimizer),
            parameter_paths: parameter_paths.to_vec(),
        },
        progress: ProgressV1 { fit_steps },
        rng: rng.map(RngSnapshotV1::from_domain),
    };
    validate_rng(dto.rng.as_ref())?;
    let text = serde_json::to_string(&dto)?;
    codec::validate_manifest_size(&text)?;
    Ok(text)
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
pub(crate) fn parse_trainer_manifest(
    text: &str,
    optimizer: &[u8],
    limits: SnapshotLimits,
) -> Result<TrainerManifestV1, SnapshotError> {
    codec::validate_manifest_size(text)?;
    if optimizer.len() > limits.max_optimizer_bytes {
        return Err(SnapshotError::Limit {
            what: "optimizer bytes",
        });
    }
    let dto: TrainerManifestV1 = codec::parse_json(text)?;
    if dto.format != TRAINER_FORMAT {
        return Err(SnapshotError::Manifest {
            reason: "unknown trainer format".into(),
        });
    }
    if dto.format_version != FORMAT_VERSION {
        return Err(SnapshotError::Version(dto.format_version));
    }
    codec::validate_hex(&dto.inference_manifest_sha256, 64)?;
    codec::validate_hex(&dto.model_revision, 32)?;
    codec::validate_hex(&dto.recipe.recipe_identity, 64)?;
    if dto.optimizer.codec != "burnpack" || dto.optimizer.burn_version != BURN_VERSION {
        return Err(SnapshotError::Manifest {
            reason: "unsupported optimizer codec or Burn version".into(),
        });
    }
    codec::validate_hex(&dto.optimizer.sha256, 64)?;
    if dto.optimizer.len != optimizer.len() || dto.optimizer.sha256 != codec::digest(optimizer) {
        return Err(SnapshotError::Digest);
    }
    validate_optimizer_paths(&dto.optimizer.parameter_paths, dto.progress.fit_steps)?;
    validate_recipe(&dto.recipe)?;
    let canonical_recipe = serde_json::to_vec(&RecipeCanonicalV1::from(&dto.recipe))?;
    if codec::hex(&Sha256::digest(canonical_recipe)) != dto.recipe.recipe_identity {
        return Err(SnapshotError::RecipeMismatch);
    }
    validate_rng(dto.rng.as_ref())?;
    if dto.progress.fit_steps > MAX_JSON_EXACT_INTEGER {
        return Err(SnapshotError::Manifest {
            reason: "fit_steps must be below 2^53".into(),
        });
    }
    Ok(dto)
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
fn validate_optimizer_paths(paths: &[String], fit_steps: u64) -> Result<(), SnapshotError> {
    if paths.len() > MAX_TENSOR_COUNT
        || paths
            .iter()
            .any(|path| path.is_empty() || path.len() > 1024 || path.chars().any(char::is_control))
        || paths.windows(2).any(|pair| pair[0] >= pair[1])
        || (fit_steps == 0 && !paths.is_empty())
        || (fit_steps > 0 && paths.is_empty())
    {
        return Err(SnapshotError::Manifest {
            reason: "invalid optimizer parameter path population".into(),
        });
    }
    Ok(())
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
fn recipe_v1(recipe: &Recipe) -> RecipeV1 {
    let objective = recipe.objective();
    RecipeV1 {
        name: recipe.recipe_name().to_owned(),
        version: recipe.recipe_version(),
        recipe_identity: String::new(),
        objective: ObjectiveV1 {
            free_bits: objective.free_bits(),
            kl_balance: objective.kl_balance(),
            kl_scale: objective.kl_scale(),
        },
        reconstruction_weight: recipe.reconstruction_weight(),
        learning_rate: recipe.learning_rate(),
        optimizer: AdamConfigV1 {
            id: Recipe::optimizer_id().to_owned(),
            version: Recipe::optimizer_version(),
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon: 0.00001,
            amsgrad: false,
            weight_decay: None,
            grad_clipping: None,
        },
    }
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
fn validate_recipe(recipe: &RecipeV1) -> Result<(), SnapshotError> {
    if recipe.name != "dynamics_controlled_reconstruction_kl_v1"
        || recipe.version != 1
        || !recipe.learning_rate.is_finite()
        || recipe.learning_rate <= 0.0
        || !recipe.reconstruction_weight.is_finite()
        || recipe.reconstruction_weight < 0.0
        || (recipe.reconstruction_weight == 0.0 && recipe.objective.kl_scale == 0.0)
        || !recipe.objective.free_bits.is_finite()
        || recipe.objective.free_bits < 0.0
        || !recipe.objective.kl_balance.is_finite()
        || !(0.0..=1.0).contains(&recipe.objective.kl_balance)
        || !recipe.objective.kl_scale.is_finite()
        || recipe.objective.kl_scale < 0.0
        || recipe.optimizer.id != "burn_adam"
        || recipe.optimizer.version != 1
        || recipe.optimizer.beta_1 != 0.9
        || recipe.optimizer.beta_2 != 0.999
        || recipe.optimizer.epsilon != 0.00001
        || recipe.optimizer.amsgrad
        || recipe.optimizer.weight_decay.is_some()
        || recipe.optimizer.grad_clipping.is_some()
    {
        return Err(SnapshotError::Manifest {
            reason: "invalid trainer recipe".into(),
        });
    }
    Ok(())
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
fn validate_rng(rng: Option<&RngSnapshotV1>) -> Result<(), SnapshotError> {
    if let Some(rng) = rng {
        if rng.algorithm_id != "philox4x32-10"
            || rng.algorithm_version != 1
            || rng.transform_version != 1
        {
            return Err(SnapshotError::Manifest {
                reason: "unsupported RNG algorithm or transform".into(),
            });
        }
        codec::validate_hex(&rng.key, 16)?;
        let mut seen = BTreeSet::new();
        for stream in &rng.streams {
            if stream.stream != "minibatch" {
                return Err(SnapshotError::Manifest {
                    reason: "unknown RNG stream".into(),
                });
            }
            codec::validate_hex(&stream.stream_id, 16)?;
            if stream.next_counter > MAX_JSON_EXACT_INTEGER {
                return Err(SnapshotError::Manifest {
                    reason: "RNG next_counter must be below 2^53".into(),
                });
            }
            if !seen.insert(stream.stream.as_str()) {
                return Err(SnapshotError::Manifest {
                    reason: "duplicate RNG stream cursor".into(),
                });
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "training", feature = "checkpoint"))]
fn parse_hex_u64(value: &str) -> Result<u64, SnapshotError> {
    codec::validate_hex(value, 16)?;
    u64::from_str_radix(value, 16).map_err(|_| SnapshotError::Manifest {
        reason: "invalid hexadecimal integer".into(),
    })
}

#[cfg(all(test, feature = "checkpoint", feature = "flex"))]
mod tests {
    use std::cell::Cell;

    use burn::tensor::Device;
    use serde_json::Value;

    use super::{
        ActionSchemaV1, ActionV1, ArchitectureV1, ConfigV1, FORMAT_VERSION, INFERENCE_FORMAT,
        InferenceManifestV1, ObservationV1, Producer, semantic_identity,
    };
    #[cfg(feature = "training")]
    use crate::dynamics::Recipe;
    use crate::dynamics::core::DynamicsConfig;
    use crate::dynamics::{ConfigInput, Init, Model, NoiseKey};
    use crate::error::SnapshotError;
    use crate::internal::codec;
    #[cfg(feature = "training")]
    use crate::snapshot::TrainerCheckpoint;
    use crate::snapshot::{ACCEPTED_INFERENCE_PRODUCERS, BURN_VERSION, Checkpoint, SnapshotLimits};

    /// A default-configuration model with keyed initialization, which leaves Flex's global RNG
    /// alone.
    fn keyed_model(device: &Device) -> Model {
        ConfigInput::resolve_layers(&[])
            .expect("the default configuration should resolve")
            .build_model_with_init(device, Init::Keyed(NoiseKey::new(53)))
            .expect("the default configuration should build a keyed model")
    }

    /// `SafeTensors` payload parses on this thread while `run` executes.
    fn weight_parses<T>(run: impl FnOnce() -> T) -> (T, usize) {
        let before = super::WEIGHT_PARSES.with(Cell::get);
        let value = run();
        (value, super::WEIGHT_PARSES.with(Cell::get) - before)
    }

    /// A save parses its serialized weights once, while public ingestion of the saved
    /// parts still parses and checks them.
    #[test]
    fn save_parses_the_weights_once_and_ingestion_still_checks_them() {
        let device = Device::flex();
        let model = keyed_model(&device);
        let (checkpoint, parses) = weight_parses(|| model.save_checkpoint().unwrap());
        assert_eq!(parses, 1, "save parses its weight payload once");
        let (parsed, parses) = weight_parses(|| {
            Checkpoint::from_parts(
                checkpoint.manifest_json().to_owned(),
                checkpoint.weights().to_vec(),
            )
        });
        let parsed = parsed.unwrap();
        assert_eq!(parses, 1, "public ingestion parses the payload");
        assert_eq!(parsed.manifest_json(), checkpoint.manifest_json());
        assert_eq!(parsed.weights(), checkpoint.weights());
    }

    /// `Checkpoint::from_parts` keeps its full validation after the save path stopped
    /// re-parsing: each malformed variant of a saved checkpoint fails with the error it failed
    /// with before, the resolved configuration's included.
    #[test]
    fn from_parts_rejects_each_malformed_variant_of_a_saved_checkpoint() {
        let device = Device::flex();
        let checkpoint = keyed_model(&device).save_checkpoint().unwrap();
        let manifest: Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
        let weights = checkpoint.weights().to_vec();
        let with_digest = |weights: &[u8]| {
            let mut manifest = manifest.clone();
            manifest["weights_sha256"] = codec::digest(weights).into();
            manifest
        };
        let with_config = |fields: &[(&str, Value)]| {
            let mut manifest = manifest.clone();
            for (field, value) in fields {
                manifest["architecture"]["resolved_config"][*field] = value.clone();
            }
            if let Ok(config) = serde_json::from_value::<ConfigV1>(
                manifest["architecture"]["resolved_config"].clone(),
            ) {
                manifest["architecture"]["semantic_identity"] = semantic_identity(&config).into();
            }
            manifest
        };
        let header_len =
            usize::try_from(u64::from_le_bytes(weights[..8].try_into().unwrap())).unwrap();
        let mut nonfinite = weights.clone();
        nonfinite[8 + header_len..12 + header_len].copy_from_slice(&f32::NAN.to_le_bytes());
        let mut integer_payload = Vec::new();
        let header = br#"{"t":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#;
        integer_payload.extend_from_slice(&(header.len() as u64).to_le_bytes());
        integer_payload.extend_from_slice(header);
        integer_payload.extend_from_slice(&[0; 4]);
        let mut wrong_digest = manifest.clone();
        wrong_digest["weights_sha256"] = "0".repeat(64).into();
        let mut wrong_specs = manifest.clone();
        wrong_specs["weights"][0]["shape"] = serde_json::json!([1, 2, 3]);
        let invalid_config = "Manifest { reason: \"invalid or unsupported resolved config\" }";
        let invalid_mixed = "Manifest { reason: \"invalid mixed components\" }";
        let cases = [
            (
                "truncated",
                manifest.clone(),
                vec![0; 4],
                "Weights { reason: \"truncated header length\" }",
            ),
            (
                "non-finite",
                with_digest(&nonfinite),
                nonfinite.clone(),
                "Weights { reason: \"non-finite tensor value\" }",
            ),
            ("digest", wrong_digest, weights.clone(), "Digest"),
            (
                "integer dtype",
                with_digest(&integer_payload),
                integer_payload.clone(),
                "Weights { reason: \"unsupported tensor dtype\" }",
            ),
            (
                "tensor metadata",
                wrong_specs,
                weights.clone(),
                "Weights { reason: \"manifest tensor metadata does not match payload\" }",
            ),
            (
                "defaults version",
                with_config(&[("defaults_version", "dynamics-defaults-v0".into())]),
                weights.clone(),
                invalid_config,
            ),
            (
                "zero width",
                with_config(&[("hidden", 0.into())]),
                weights.clone(),
                invalid_config,
            ),
            (
                "inexact JSON width",
                with_config(&[("hidden", (1_u64 << 53).into())]),
                weights.clone(),
                invalid_config,
            ),
            (
                "unimix",
                with_config(&[("unimix", 1.0.into())]),
                weights.clone(),
                invalid_config,
            ),
            (
                "scalar reward range",
                with_config(&[("reward_symlog_range", 3.0.into())]),
                weights.clone(),
                invalid_config,
            ),
            (
                "reward grid",
                with_config(&[
                    ("reward_bins", 2.into()),
                    ("reward_symlog_range", (-1.0).into()),
                ]),
                weights.clone(),
                invalid_config,
            ),
            (
                "action schema",
                with_config(&[(
                    "action_schema",
                    serde_json::json!({"kind": "discrete_one_hot", "cardinality": 3}),
                )]),
                weights.clone(),
                "Manifest { reason: \"invalid action schema\" }",
            ),
            (
                "pixel",
                with_config(&[("pixel", serde_json::json!([1, 2, 3]))]),
                weights.clone(),
                "Manifest { reason: \"invalid pixel dimensions\" }",
            ),
            (
                "inexact JSON pixel",
                with_config(&[("pixel", serde_json::json!([1_u64 << 53, 1, 1]))]),
                weights.clone(),
                "Manifest { reason: \"invalid pixel dimensions\" }",
            ),
            (
                "empty mixed",
                with_config(&[("mixed", serde_json::json!([]))]),
                weights.clone(),
                invalid_mixed,
            ),
            (
                "mixed width",
                with_config(&[("mixed", serde_json::json!([{"state": {"dim": 3}}]))]),
                weights.clone(),
                invalid_mixed,
            ),
            (
                "zero mixed part",
                with_config(&[(
                    "mixed",
                    serde_json::json!([{"state": {"dim": 4}}, {"state": {"dim": 0}}]),
                )]),
                weights.clone(),
                invalid_mixed,
            ),
            (
                "inexact JSON mixed",
                with_config(&[(
                    "mixed",
                    serde_json::json!([{"pixels": {"channels": 1_u64 << 53, "height": 1, "width": 1}}]),
                )]),
                weights.clone(),
                invalid_mixed,
            ),
            (
                "mixed with pixel",
                with_config(&[
                    ("pixel", serde_json::json!([1, 2, 2])),
                    ("mixed", serde_json::json!([{"state": {"dim": 4}}])),
                ]),
                weights.clone(),
                invalid_mixed,
            ),
        ];
        for (name, manifest, weights, expected) in cases {
            let error = Checkpoint::from_parts(serde_json::to_string(&manifest).unwrap(), weights)
                .expect_err(name);
            assert_eq!(format!("{error:?}"), expected, "{name}");
        }
        // `mixed` is absent or a non-empty array of known parts; anything else fails to parse.
        for (name, value) in [
            ("null mixed", Value::Null),
            ("mixed object", serde_json::json!({"state": {"dim": 4}})),
            ("unknown part", serde_json::json!([{"audio": {"dim": 4}}])),
            (
                "unknown member",
                serde_json::json!([{"state": {"dim": 4, "offset": 0}}]),
            ),
        ] {
            let error = Checkpoint::from_parts(
                serde_json::to_string(&with_config(&[("mixed", value)])).unwrap(),
                weights.clone(),
            )
            .expect_err(name);
            assert!(
                matches!(&error, SnapshotError::JsonPath { path, .. }
                    if path.starts_with("architecture.resolved_config.mixed")),
                "{name}: {error:?}"
            );
        }
        let error = Checkpoint::from_parts_with_limits(
            checkpoint.manifest_json().to_owned(),
            checkpoint.weights().to_vec(),
            SnapshotLimits::default().with_max_weights_bytes(16),
        )
        .unwrap_err();
        assert_eq!(format!("{error:?}"), "Limit { what: \"weights bytes\" }");
    }

    #[test]
    fn manifest_identity_v1_matches_the_recorded_goldens() {
        let report = crate::dynamics::config::identity_fixtures()
            .into_iter()
            .map(|(name, config)| {
                format!("{name} {}\n", semantic_identity(&super::config_v1(&config)))
            })
            .collect::<String>();
        println!("{report}");
        assert_eq!(
            report,
            concat!(
                r#"defaults b5c0d95d5a8db722a02b5f15fe16bb33e1be57ded55412e42b9c5c83d67d7f75"#,
                "\n",
                r#"pixel-continuous-twohot 140ff0ce35d64d14b4942f87e5c9271207a3862cdcbffb843f24e9593fe59cf3"#,
                "\n",
                r#"mixed b51991f9b82749acb4e54095848ba7531474af108bd0ccb9257c79a973e5cf06"#,
                "\n",
            )
        );
    }

    #[test]
    fn scalar_reward_manifest_requires_default_symlog_range_after_identity_recompute() {
        let device = Device::flex();
        let checkpoint = keyed_model(&device).save_checkpoint().unwrap();
        let mut manifest: Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
        let resolved_config = &mut manifest["architecture"]["resolved_config"];
        resolved_config["reward_bins"] = serde_json::json!(1);
        resolved_config["reward_symlog_range"] = serde_json::json!(-1.0);

        let config: ConfigV1 = serde_json::from_value(resolved_config.clone()).unwrap();
        manifest["architecture"]["semantic_identity"] = semantic_identity(&config).into();

        let error = Checkpoint::from_parts(
            serde_json::to_string(&manifest).unwrap(),
            checkpoint.weights().to_vec(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            SnapshotError::Manifest { reason }
                if reason == "invalid or unsupported resolved config"
        ));
    }

    #[test]
    fn inference_ingress_rejects_derived_dimension_overflow_after_identity_recompute() {
        let resolved_config = ConfigV1 {
            defaults_version: crate::dynamics::DYNAMICS_DEFAULTS_VERSION.into(),
            hidden: 8,
            groups: 2,
            classes: 3,
            feature: 8,
            obs_dim: 4,
            n_actions: 2,
            action_schema: ActionSchemaV1::DiscreteOneHot { cardinality: 2 },
            pixel: None,
            mixed: None,
            unimix: 0.0,
            reward_bins: 0,
            reward_symlog_range: DynamicsConfig::default().reward_symlog_range,
        };
        let mut weights = (19_u64).to_le_bytes().to_vec();
        weights.extend_from_slice(br#"{"__metadata__":{}}"#);
        let manifest = InferenceManifestV1 {
            format: INFERENCE_FORMAT.into(),
            format_version: FORMAT_VERSION,
            model_revision: "00000000000000000000000000000001".into(),
            architecture: ArchitectureV1 {
                family: "dynamics".into(),
                semantic_identity: semantic_identity(&resolved_config),
                resolved_config,
                output_meaning: "categorical latent, reconstructed observation".into(),
            },
            observation: ObservationV1 {
                dim: 4,
                dtype: "F32".into(),
                preprocessing: "identity".into(),
            },
            action: ActionV1 {
                dim: 2,
                dtype: "F32".into(),
                encoding: "real_vector".into(),
            },
            weights: Vec::new(),
            weights_sha256: codec::digest(&weights),
            producer: Producer {
                package_version: env!("CARGO_PKG_VERSION").into(),
                burn_version: BURN_VERSION.into(),
                features: Vec::new(),
                backend_device: "test".into(),
            },
        };
        let manifest = serde_json::to_value(manifest).unwrap();
        assert!(
            Checkpoint::from_parts(serde_json::to_string(&manifest).unwrap(), weights.clone(),)
                .is_ok()
        );

        let mut manifest = manifest;
        let resolved_config = &mut manifest["architecture"]["resolved_config"];
        resolved_config["groups"] = serde_json::json!(1_u64 << 52);
        resolved_config["classes"] = serde_json::json!(1_u64 << 52);

        let config: ConfigV1 = serde_json::from_value(resolved_config.clone()).unwrap();
        manifest["architecture"]["semantic_identity"] = semantic_identity(&config).into();

        let error =
            Checkpoint::from_parts(serde_json::to_string(&manifest).unwrap(), weights).unwrap_err();
        assert!(matches!(error, SnapshotError::Manifest { .. }));
    }

    /// Burn versions that no accepted-producer list may contain: near misses of the current
    /// version and of the examples in the supported-producer policy, compared as exact strings.
    fn unlisted_burn_versions() -> Vec<String> {
        let versions = ["0.21.0", "0.22.0-rc.1", "0.22.00", ""]
            .map(str::to_owned)
            .into_iter()
            .chain([
                format!("{BURN_VERSION}-rc.1"),
                format!("{BURN_VERSION}0"),
                format!("v{BURN_VERSION}"),
                format!(" {BURN_VERSION}"),
            ])
            .collect::<Vec<_>>();
        for version in &versions {
            assert!(
                !ACCEPTED_INFERENCE_PRODUCERS.contains(&version.as_str()),
                "{version:?} must stay unlisted for these tests"
            );
        }
        versions
    }

    /// Inference ingestion accepts every listed producer version and no other string.
    #[test]
    fn inference_ingestion_accepts_exactly_the_listed_burn_versions() {
        assert_eq!(
            ACCEPTED_INFERENCE_PRODUCERS
                .iter()
                .filter(|version| **version == BURN_VERSION)
                .count(),
            1,
            "the accepted list names BURN_VERSION once"
        );
        let checkpoint = keyed_model(&Device::flex()).save_checkpoint().unwrap();
        let manifest: Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
        let with_version = |version: &str| {
            let mut manifest = manifest.clone();
            manifest["producer"]["burn_version"] = version.into();
            Checkpoint::from_parts(
                serde_json::to_string(&manifest).unwrap(),
                checkpoint.weights().to_vec(),
            )
        };
        for version in ACCEPTED_INFERENCE_PRODUCERS {
            let parsed = with_version(version)
                .unwrap_or_else(|error| panic!("listed {version:?} rejected: {error:?}"));
            let parsed: Value = serde_json::from_str(parsed.manifest_json()).unwrap();
            assert_eq!(parsed["producer"]["burn_version"], *version);
        }
        for version in unlisted_burn_versions() {
            let error = with_version(&version).expect_err(&version);
            assert_eq!(
                format!("{error:?}"),
                "Manifest { reason: \"invalid inference metadata or enum value\" }",
                "{version:?}"
            );
        }
    }

    /// Trainer ingestion stays exact, because `burnpack` has no cross-version guarantee: it
    /// accepts `BURN_VERSION` and refuses every other version, inference-only list entries
    /// included.
    #[cfg(feature = "training")]
    #[test]
    fn trainer_ingestion_accepts_only_the_exact_burn_version() {
        // The manifest parser checks the optimizer bytes' length and digest, not their codec.
        let optimizer = b"optimizer record".to_vec();
        let manifest = super::encode_trainer_manifest(
            "inference manifest",
            1,
            &Recipe::default(),
            &optimizer,
            &[],
            0,
            None,
        )
        .unwrap();
        let manifest: Value = serde_json::from_str(&manifest).unwrap();
        assert_eq!(manifest["optimizer"]["burn_version"], BURN_VERSION);
        let with_version = |version: &str| {
            let mut manifest = manifest.clone();
            manifest["optimizer"]["burn_version"] = version.into();
            TrainerCheckpoint::from_parts(
                serde_json::to_string(&manifest).unwrap(),
                optimizer.clone(),
                SnapshotLimits::default(),
            )
        };
        with_version(BURN_VERSION).unwrap();
        let rejected = ACCEPTED_INFERENCE_PRODUCERS
            .iter()
            .filter(|version| **version != BURN_VERSION)
            .map(|version| (*version).to_owned())
            .chain(unlisted_burn_versions());
        for version in rejected {
            let error = with_version(&version).expect_err(&version);
            assert_eq!(
                format!("{error:?}"),
                "Manifest { reason: \"unsupported optimizer codec or Burn version\" }",
                "{version:?}"
            );
        }
    }
}

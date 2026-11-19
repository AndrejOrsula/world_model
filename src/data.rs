//! Transition batch inputs and their validation, from host columns or device tensors.

use burn::tensor::Tensor;

use crate::error::DataError;
use crate::internal::validate;

/// Device tensors for the compatibility batch path.
///
/// Validation checks tensor dimensions before asynchronously reading values to host memory.
/// This path uses the shared mask semantics of [`ValidatedBatch`].
#[derive(Debug)]
pub struct DeviceTransitionBatchInput {
    observations: Tensor<3>,
    actions: Tensor<3>,
    rewards: Tensor<3>,
    continues: Tensor<3>,
    mask: Tensor<2>,
}

impl DeviceTransitionBatchInput {
    /// Store compatibility-path tensors for asynchronous validation.
    ///
    /// Expected shapes are `[batch, steps, obs_dim]`, `[batch, steps, action_dim]`,
    /// `[batch, steps, 1]` for rewards and continuations, and `[batch, steps]` for the mask. This
    /// constructor does not check dimensions or values; [`ValidatedBatch::try_from_device`] checks
    /// dimensions before readback and values after readback.
    pub fn new(
        observations: Tensor<3>,
        actions: Tensor<3>,
        rewards: Tensor<3>,
        continues: Tensor<3>,
        mask: Tensor<2>,
    ) -> Self {
        Self {
            observations,
            actions,
            rewards,
            continues,
            mask,
        }
    }

    pub fn observations(&self) -> &Tensor<3> {
        &self.observations
    }
    pub fn actions(&self) -> &Tensor<3> {
        &self.actions
    }
    pub fn rewards(&self) -> &Tensor<3> {
        &self.rewards
    }
    pub fn continues(&self) -> &Tensor<3> {
        &self.continues
    }
    pub fn mask(&self) -> &Tensor<2> {
        &self.mask
    }
}

/// Dimensions of a dense batch, with each column flattened in batch-major, time-major order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchShape {
    batch: usize,
    steps: usize,
    obs_dim: usize,
    action_dim: usize,
}

/// Caller-selected bounds for validated transition payloads. The default caps
/// payload elements and bytes at `isize::MAX`, while checked arithmetic still
/// rejects dimensions that cannot be represented. Byte limits cover value
/// payloads, not allocator bookkeeping or tensor backend workspace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct DataLimits {
    max_elements: usize,
    max_bytes: usize,
}

impl DataLimits {
    /// Set maximum counted payload elements and bytes.
    pub const fn new(max_elements: usize, max_bytes: usize) -> Self {
        Self {
            max_elements,
            max_bytes,
        }
    }

    pub const fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = max_elements;
        self
    }

    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    pub const fn max_elements(self) -> usize {
        self.max_elements
    }
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }
}

impl Default for DataLimits {
    fn default() -> Self {
        Self::new(isize::MAX as usize, isize::MAX as usize)
    }
}

impl BatchShape {
    /// Create a batch shape. Validation requires positive batch, steps, and observation width;
    /// action width may be zero.
    pub const fn new(batch: usize, steps: usize, obs_dim: usize, action_dim: usize) -> Self {
        Self {
            batch,
            steps,
            obs_dim,
            action_dim,
        }
    }

    pub const fn batch_size(self) -> usize {
        self.batch
    }
    pub const fn steps(self) -> usize {
        self.steps
    }
    pub const fn obs_dim(self) -> usize {
        self.obs_dim
    }
    pub const fn action_dim(self) -> usize {
        self.action_dim
    }
}

/// Host-owned dense columns for the compatibility batch path.
///
/// Observations and actions contain `batch * steps * feature_width` values. Rewards,
/// continuation targets, and mask contain `batch * steps` values. [`ValidatedBatch::try_from`]
/// rejects dimension mismatches, non-finite values, and non-binary continuation or mask values.
#[derive(Clone, Debug)]
pub struct TransitionBatchInput {
    shape: BatchShape,
    observations: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    continues: Vec<f32>,
    mask: Vec<f32>,
}

impl TransitionBatchInput {
    /// Store columns for validation. Validation errors are returned by
    /// [`ValidatedBatch::try_from`].
    pub fn new(
        shape: BatchShape,
        observations: Vec<f32>,
        actions: Vec<f32>,
        rewards: Vec<f32>,
        continues: Vec<f32>,
        mask: Vec<f32>,
    ) -> Self {
        Self {
            shape,
            observations,
            actions,
            rewards,
            continues,
            mask,
        }
    }

    /// Caller-declared dimensions; the columns are checked against them only by
    /// [`ValidatedBatch::try_from`].
    pub const fn shape(&self) -> BatchShape {
        self.shape
    }
    pub fn observations(&self) -> &[f32] {
        &self.observations
    }
    pub fn actions(&self) -> &[f32] {
        &self.actions
    }
    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }
    pub fn continues(&self) -> &[f32] {
        &self.continues
    }
    pub fn mask(&self) -> &[f32] {
        &self.mask
    }
}

/// A [`TransitionBatchInput`] whose columns match its shape and hold finite values, with every
/// continuation target and mask entry `0.0` or `1.0`.
///
/// Conversion returns [`DataError`] for invalid dimensions, values, or overflowing sizes.
#[derive(Clone, Debug)]
pub struct ValidatedBatch(TransitionBatchInput);
impl ValidatedBatch {
    /// Read a device-resident batch asynchronously, then apply host batch validation.
    ///
    /// This method never blocks the calling thread. Callers must await it on an executor
    /// that can drive the backend's asynchronous readbacks. Tensor dimension errors are
    /// returned before readback; value errors are returned after readback.
    pub async fn try_from_device(input: DeviceTransitionBatchInput) -> Result<Self, DataError> {
        let shape = batch_device_shape(&input)?;
        let observations = readback("observations", input.observations).await?;
        let actions = readback("actions", input.actions).await?;
        let rewards = readback("rewards", input.rewards).await?;
        let continues = readback("continues", input.continues).await?;
        let mask = readback("mask", input.mask).await?;
        Self::try_from(TransitionBatchInput {
            shape,
            observations,
            actions,
            rewards,
            continues,
            mask,
        })
    }

    pub fn batch_size(&self) -> usize {
        self.0.shape.batch
    }
    pub fn steps(&self) -> usize {
        self.0.shape.steps
    }
    pub fn obs_dim(&self) -> usize {
        self.0.shape.obs_dim
    }
    pub fn action_dim(&self) -> usize {
        self.0.shape.action_dim
    }
    pub fn observations(&self) -> &[f32] {
        &self.0.observations
    }
    pub fn actions(&self) -> &[f32] {
        &self.0.actions
    }
    pub fn rewards(&self) -> &[f32] {
        &self.0.rewards
    }
    pub fn continues(&self) -> &[f32] {
        &self.0.continues
    }
    pub fn mask(&self) -> &[f32] {
        &self.0.mask
    }
}

async fn readback<const D: usize>(
    field: &'static str,
    tensor: Tensor<D>,
) -> Result<Vec<f32>, DataError> {
    tensor
        .into_data_async()
        .await
        .map_err(|_| DataError::TensorReadback { field })?
        .try_to_vec::<f32>()
        .map_err(|_| DataError::TensorReadback { field })
}

impl TryFrom<TransitionBatchInput> for ValidatedBatch {
    type Error = DataError;
    fn try_from(input: TransitionBatchInput) -> Result<Self, Self::Error> {
        let shape = input.shape;
        require_observation_width(shape.obs_dim)?;
        let sizes = batch_column_sizes(shape)?;
        validate_batch_lengths(&input, sizes)?;
        validate_batch_finite(&input)?;
        require_batch_and_steps(shape.batch, shape.steps)?;
        validate_batch_binary(&input)?;
        Ok(Self(input))
    }
}

/// The compatibility batch path requires a positive observation width.
fn require_observation_width(obs_dim: usize) -> Result<(), DataError> {
    if obs_dim == 0 {
        return Err(DataError::Shape {
            field: "obs_dim",
            expected: vec![1],
            actual: vec![0],
        });
    }
    Ok(())
}

/// The compatibility batch path reports an empty batch or sequence as one `batch/steps`
/// dimension: `expected [1]` means at least one.
fn require_batch_and_steps(batch: usize, steps: usize) -> Result<(), DataError> {
    if batch == 0 || steps == 0 {
        return Err(DataError::Shape {
            field: "batch/steps",
            expected: vec![1],
            actual: vec![batch.min(steps)],
        });
    }
    Ok(())
}

/// Observation, action and per-row element counts of a compatibility batch. A row count
/// that overflows is reported against observations, the first column it sizes.
fn batch_column_sizes(shape: BatchShape) -> Result<[usize; 3], DataError> {
    let rows = shape
        .batch
        .checked_mul(shape.steps)
        .ok_or(DataError::DimensionOverflow {
            field: "observations",
        })?;
    let observations = rows
        .checked_mul(shape.obs_dim)
        .ok_or(DataError::DimensionOverflow {
            field: "observations",
        })?;
    let actions = rows
        .checked_mul(shape.action_dim)
        .ok_or(DataError::DimensionOverflow { field: "actions" })?;
    Ok([observations, actions, rows])
}

/// Each compatibility column holds exactly the element count its shape requires.
fn validate_batch_lengths(
    input: &TransitionBatchInput,
    [observations, actions, rows]: [usize; 3],
) -> Result<(), DataError> {
    validate::shape(
        "observations",
        vec![input.observations.len()],
        &[observations],
    )?;
    validate::shape("actions", vec![input.actions.len()], &[actions])?;
    validate::shape("rewards", vec![input.rewards.len()], &[rows])?;
    validate::shape("continues", vec![input.continues.len()], &[rows])?;
    validate::shape("mask", vec![input.mask.len()], &[rows])
}

/// Every compatibility column is finite, checked in column order.
fn validate_batch_finite(input: &TransitionBatchInput) -> Result<(), DataError> {
    for (name, values) in [
        ("observations", &input.observations),
        ("actions", &input.actions),
        ("rewards", &input.rewards),
        ("continues", &input.continues),
        ("mask", &input.mask),
    ] {
        validate::finite(name, values)?;
    }
    Ok(())
}

/// Continuation targets are binary, as `dynamics::sequence_objective::SequenceInputs` documents
/// and the transition path checks; the mask is binary loss weights.
fn validate_batch_binary(input: &TransitionBatchInput) -> Result<(), DataError> {
    for (field, values) in [("continues", &input.continues), ("mask", &input.mask)] {
        if let Some(index) = values.iter().position(|x| *x != 0.0 && *x != 1.0) {
            return Err(DataError::InvalidValue { field, index });
        }
    }
    Ok(())
}

/// Dense dimensions of compatibility device input: nonzero, overflow-free and consistently
/// laid out.
fn batch_device_shape(input: &DeviceTransitionBatchInput) -> Result<BatchShape, DataError> {
    let [batch, steps, obs_dim] = input.observations.dims();
    let [_, _, action_dim] = input.actions.dims();
    require_batch_and_steps(batch, steps)?;
    require_observation_width(obs_dim)?;
    check_dense_sizes(batch, steps, obs_dim, action_dim)?;
    check_batch_device_layout(input, [batch, steps, action_dim])?;
    Ok(BatchShape::new(batch, steps, obs_dim, action_dim))
}

/// Compatibility device actions, rewards, continuations and mask share the observations'
/// batch and step dimensions; rewards and continuations have width one.
fn check_batch_device_layout(
    input: &DeviceTransitionBatchInput,
    [batch, steps, action_dim]: [usize; 3],
) -> Result<(), DataError> {
    validate::shape(
        "actions",
        input.actions.dims().to_vec(),
        &[batch, steps, action_dim],
    )?;
    validate::shape("rewards", input.rewards.dims().to_vec(), &[batch, steps, 1])?;
    validate::shape(
        "continues",
        input.continues.dims().to_vec(),
        &[batch, steps, 1],
    )?;
    validate::shape("mask", input.mask.dims().to_vec(), &[batch, steps])
}

/// Meaning of the required action columns in the additive transition-data path.
///
/// A tensor width alone does not identify whether actions are categories or real
/// controls. Continuous bounds are inclusive and apply only to valid rows.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ActionSchema {
    DiscreteOneHot {
        /// Number of categories, which is also the action width; validation requires at least
        /// one and exactly one `1.0` among each valid row's otherwise zero actions.
        cardinality: usize,
    },
    Continuous {
        /// Finite inclusive lower bound per action column; its length is the action width.
        lower_bounds: Vec<f32>,
        /// Finite inclusive upper bound per action column, no lower than the matching
        /// `lower_bounds` entry.
        upper_bounds: Vec<f32>,
        /// Non-blank unit label per action column, in column order.
        units: Vec<String>,
        /// Non-blank label of the preprocessing applied to the actions, such as `identity`.
        /// Validation checks only that it is non-blank; it enters the semantic identity.
        preprocessing: String,
    },
}

impl ActionSchema {
    /// Number of action columns described: `cardinality` for one-hot actions and the
    /// `lower_bounds` length for continuous ones. Validation requires it to equal `action_dim`.
    pub fn width(&self) -> usize {
        match self {
            Self::DiscreteOneHot { cardinality } => *cardinality,
            Self::Continuous { lower_bounds, .. } => lower_bounds.len(),
        }
    }

    /// Stable, versioned material for model-semantic identity. Continuous values
    /// use exact f32 bit patterns, and strings use UTF-8 hex to avoid ambiguity.
    pub fn semantic_identity_material(&self) -> String {
        match self {
            Self::DiscreteOneHot { cardinality } => format!("discrete_one_hot:v1:{cardinality}"),
            Self::Continuous {
                lower_bounds,
                upper_bounds,
                units,
                preprocessing,
            } => {
                let mut out = format!("continuous:v1:{}", lower_bounds.len());
                for (lower, upper) in lower_bounds.iter().zip(upper_bounds) {
                    out.push_str(&format!(":{:08x}:{:08x}", lower.to_bits(), upper.to_bits()));
                }
                for unit in units {
                    out.push(':');
                    append_hex(&mut out, unit.as_bytes());
                }
                out.push(':');
                append_hex(&mut out, preprocessing.as_bytes());
                out
            }
        }
    }
}

fn append_hex(out: &mut String, bytes: &[u8]) {
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
}

/// Sparse labels aligned to flattened transition positions `b * T + t`.
/// Successor values are explicit `o_{t+1}` targets supplied by the producer;
/// validation never derives them from the next dense row or an autoreset value.
#[derive(Clone, Debug)]
pub struct PackedTargetBlock {
    indices: Vec<usize>,
    width: usize,
    values: Vec<f32>,
}

impl PackedTargetBlock {
    /// Store sparse values for validation by [`ValidatedTransitionBatch`].
    ///
    /// Values are row-major with `indices.len() * width` elements. Each index names
    /// flattened transition `b * steps + t`; validation checks width, value count and
    /// finiteness, then requires indices to be sorted, unique, in range, and on valid rows.
    pub fn new(indices: Vec<usize>, width: usize, values: Vec<f32>) -> Self {
        Self {
            indices,
            width,
            values,
        }
    }

    /// Flattened transition `b * steps + t` of each packed row; validation requires them
    /// sorted, unique, below `batch * steps`, and on valid rows.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    /// Values per packed row: `obs_dim` for successors and `1` for rewards and continuations.
    pub const fn width(&self) -> usize {
        self.width
    }
    /// Row-major values, `width` per entry of [`Self::indices`] and in the same order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Meaning of a packed continuation target for the outgoing action at its row.
/// Termination always disables bootstrap. Truncation either preserves bootstrap
/// (`BootstrapAtTruncation`) or ends it (`EpisodeEndAtTruncation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ContinuationConvention {
    BootstrapAtTruncation,
    EpisodeEndAtTruncation,
}

/// Per-transition metadata. Episode fields are an atomic group: all three are
/// supplied together or all are absent. `dt` is stored elapsed time only; v1
/// models do not learn time conditioning.
#[derive(Clone, Debug, Default)]
pub struct TransitionMetadata {
    terminated: Option<Vec<bool>>,
    truncated: Option<Vec<bool>>,
    reset_before_current: Option<Vec<bool>>,
    dt: Option<Vec<f32>>,
}

impl TransitionMetadata {
    /// Store optional per-transition metadata for batch validation.
    ///
    /// `terminated`, `truncated`, and `reset_before_current` must be supplied together
    /// or all omitted; each supplied column and optional `dt` must have `batch * steps`
    /// entries. Validation checks those lengths, boundary resets, and positive finite `dt`
    /// on valid rows. This constructor does not perform those checks.
    pub fn new(
        terminated: Option<Vec<bool>>,
        truncated: Option<Vec<bool>>,
        reset_before_current: Option<Vec<bool>>,
        dt: Option<Vec<f32>>,
    ) -> Self {
        Self {
            terminated,
            truncated,
            reset_before_current,
            dt,
        }
    }

    /// Per-row flag that the episode terminates with this row's transition, which forces a
    /// packed continuation target of `0.0`. `None` when the episode group is omitted.
    pub fn terminated(&self) -> Option<&[bool]> {
        self.terminated.as_deref()
    }
    /// Per-row flag that the episode is truncated with this row's transition; the
    /// [`ContinuationConvention`] sets its continuation target. `None` when the episode group
    /// is omitted.
    pub fn truncated(&self) -> Option<&[bool]> {
        self.truncated.as_deref()
    }
    /// Per-row flag that this row starts a new episode. Validation requires it on a valid row
    /// whose previous step in the same sample is valid and terminated or truncated. `None` when
    /// the episode group is omitted.
    pub fn reset_before_current(&self) -> Option<&[bool]> {
        self.reset_before_current.as_deref()
    }
    /// Per-row elapsed time; validation requires positive finite values on valid rows. It is
    /// independent of the episode group.
    pub fn dt(&self) -> Option<&[f32]> {
        self.dt.as_deref()
    }
}

fn validate_metadata_shapes(metadata: &TransitionMetadata, rows: usize) -> Result<(), DataError> {
    episode_boundaries(metadata, rows)?;
    if let Some(dt) = &metadata.dt {
        validate::shape("dt", vec![dt.len()], &[rows])?;
    }
    Ok(())
}

/// The episode boundary vectors `[terminated, truncated, reset_before_current]`: all present
/// or all absent, and each sized to `rows`.
fn episode_boundaries(
    metadata: &TransitionMetadata,
    rows: usize,
) -> Result<Option<[&[bool]; 3]>, DataError> {
    let has_terminated = metadata.terminated.is_some();
    let has_truncated = metadata.truncated.is_some();
    let has_reset = metadata.reset_before_current.is_some();
    if has_terminated != has_truncated || has_terminated != has_reset {
        return Err(DataError::InvalidValue {
            field: "episode_metadata.atomic_group",
            index: 0,
        });
    }
    let (Some(terminated), Some(truncated), Some(reset)) = (
        &metadata.terminated,
        &metadata.truncated,
        &metadata.reset_before_current,
    ) else {
        return Ok(None);
    };
    for (field, values) in [
        ("terminated", terminated),
        ("truncated", truncated),
        ("reset_before_current", reset),
    ] {
        validate::shape(field, vec![values.len()], &[rows])?;
    }
    Ok(Some([terminated, truncated, reset]))
}

/// New successor-aligned batch input. Dense observations, actions, validity,
/// schema, and metadata are host-owned; sparse labels are independently optional.
/// A packed index names the transition from current row `(b,t)` under `a_t`;
/// reward and continuation labels use that same transition, while a successor
/// block stores its separately supplied `o_{t+1}` target.
/// An all-padding batch is structurally representable; a fitting recipe must
/// reject it when no enabled objective term has eligible rows.
///
/// Validation returns [`DataError`] for malformed dimensions, schema, metadata, padding,
/// packed indices, or values. Payload limits are checked before finite-value validation.
#[derive(Clone, Debug)]
pub struct TransitionDataInput {
    shape: BatchShape,
    observations: Vec<f32>,
    actions: Vec<f32>,
    valid: Vec<bool>,
    action_schema: Option<ActionSchema>,
    successors: Option<PackedTargetBlock>,
    rewards: Option<PackedTargetBlock>,
    continuations: Option<PackedTargetBlock>,
    continuation_convention: Option<ContinuationConvention>,
    metadata: TransitionMetadata,
}

impl TransitionDataInput {
    /// Store host-owned dense columns and optional transition labels for validation.
    ///
    /// Dense columns are flattened batch-major, then time-major: observations have
    /// `batch * steps * obs_dim` values, actions have `batch * steps * action_dim`, and
    /// `valid` has `batch * steps` entries. `action_schema` is required at validation;
    /// sparse successor, reward, and continuation blocks are independently optional.
    /// Continuations require a convention when present. Construction does not validate
    /// shapes, metadata, padding, schema, or packed labels; see
    /// [`ValidatedTransitionBatch::try_from_with_limits`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shape: BatchShape,
        observations: Vec<f32>,
        actions: Vec<f32>,
        valid: Vec<bool>,
        action_schema: Option<ActionSchema>,
        successors: Option<PackedTargetBlock>,
        rewards: Option<PackedTargetBlock>,
        continuations: Option<PackedTargetBlock>,
        continuation_convention: Option<ContinuationConvention>,
        metadata: TransitionMetadata,
    ) -> Self {
        Self {
            shape,
            observations,
            actions,
            valid,
            action_schema,
            successors,
            rewards,
            continuations,
            continuation_convention,
            metadata,
        }
    }
}

/// Host-validated new transition data. Private fields prevent bypassing schema,
/// alignment, padding, and boundary checks.
#[derive(Clone, Debug)]
pub struct ValidatedTransitionBatch(TransitionDataInput);

impl ValidatedTransitionBatch {
    /// Validated dimensions; batch, steps and observation width are nonzero.
    pub fn shape(&self) -> BatchShape {
        self.0.shape
    }
    pub fn observations(&self) -> &[f32] {
        &self.0.observations
    }
    pub fn actions(&self) -> &[f32] {
        &self.0.actions
    }
    pub fn valid(&self) -> &[bool] {
        &self.0.valid
    }
    /// Number of non-padding rows across all samples, counted from [`Self::valid`] on each call.
    pub fn valid_rows(&self) -> usize {
        self.0.valid.iter().filter(|row| **row).count()
    }
    /// Action schema, checked against `action_dim` and the actions of every valid row.
    ///
    /// # Panics
    ///
    /// Panics if no schema is stored, which cannot happen: validation rejects input without
    /// one.
    pub fn action_schema(&self) -> &ActionSchema {
        self.0
            .action_schema
            .as_ref()
            .expect("validated transition batch always has an action schema")
    }
    /// Producer-supplied `o_{t+1}` targets, `obs_dim` wide, on valid rows; `None` when not
    /// supplied.
    pub fn successors(&self) -> Option<&PackedTargetBlock> {
        self.0.successors.as_ref()
    }
    /// Reward of each indexed transition under its action, one value per index, on valid rows;
    /// `None` when not supplied.
    pub fn rewards(&self) -> Option<&PackedTargetBlock> {
        self.0.rewards.as_ref()
    }
    /// Binary continuation targets, one per index, on valid rows: `0.0` at terminated rows and
    /// set by [`Self::continuation_convention`] at truncated rows. `None` when not supplied.
    pub fn continuations(&self) -> Option<&PackedTargetBlock> {
        self.0.continuations.as_ref()
    }
    /// Truncation semantics for continuation targets; always `Some` when
    /// [`Self::continuations`] is, and may be `Some` without them.
    pub fn continuation_convention(&self) -> Option<ContinuationConvention> {
        self.0.continuation_convention
    }
    /// Episode boundaries and step durations, with lengths, resets after valid boundaries and
    /// valid-row `dt` values checked.
    pub fn metadata(&self) -> &TransitionMetadata {
        &self.0.metadata
    }

    /// Read arbitrary device tensors asynchronously, then apply the exact host
    /// validation path. No executor or runtime is created or hidden here.
    #[allow(
        clippy::large_futures,
        reason = "device readbacks are awaited sequentially"
    )]
    pub async fn try_from_device(input: DeviceTransitionDataInput) -> Result<Self, DataError> {
        Self::try_from_device_with_limits(input, DataLimits::default()).await
    }

    /// Device ingress with caller-selected limits. Shape and payload limits are
    /// checked before starting asynchronous readback.
    #[allow(
        clippy::large_futures,
        reason = "device readbacks are awaited sequentially"
    )]
    pub async fn try_from_device_with_limits(
        input: DeviceTransitionDataInput,
        limits: DataLimits,
    ) -> Result<Self, DataError> {
        let shape = prevalidate_device(&input, limits)?;
        let observations = readback("observations", input.observations).await?;
        let actions = readback("actions", input.actions).await?;
        let valid = valid_flags(readback("valid", input.valid).await?)?;
        let [successors, rewards, continuations] =
            read_target_blocks([input.successors, input.rewards, input.continuations]).await?;
        Self::try_from_with_limits(
            TransitionDataInput::new(
                shape,
                observations,
                actions,
                valid,
                input.action_schema,
                successors,
                rewards,
                continuations,
                input.continuation_convention,
                input.metadata,
            ),
            limits,
        )
    }
}

/// Device-resident inputs for explicit asynchronous ingress. Sparse indices and
/// metadata remain host-owned, while their dense value tensors are read back.
/// Before readback, ingress checks dense tensor shapes, metadata completeness and lengths,
/// schema validity, packed block shapes, index ordering and range, and payload limits. After
/// readback, it checks tensor values, padding, metadata boundaries, packed-target alignment, and
/// remaining transition semantics.
#[derive(Debug)]
pub struct DeviceTransitionDataInput {
    observations: Tensor<3>,
    actions: Tensor<3>,
    valid: Tensor<2>,
    action_schema: Option<ActionSchema>,
    successors: Option<DevicePackedTargetBlock>,
    rewards: Option<DevicePackedTargetBlock>,
    continuations: Option<DevicePackedTargetBlock>,
    continuation_convention: Option<ContinuationConvention>,
    metadata: TransitionMetadata,
}

impl DeviceTransitionDataInput {
    /// Store device dense tensors and host-owned schema, indices, and metadata for ingress.
    ///
    /// Dense tensor shapes are `[batch, steps, obs_dim]`, `[batch, steps, action_dim]`,
    /// and `[batch, steps]` for validity. Optional sparse labels and continuation semantics
    /// match [`TransitionDataInput`]. This constructor performs no checks; asynchronous
    /// ingress validates dimensions and host metadata before readback, then validates
    /// tensor values and transition alignment afterward.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        observations: Tensor<3>,
        actions: Tensor<3>,
        valid: Tensor<2>,
        action_schema: Option<ActionSchema>,
        successors: Option<DevicePackedTargetBlock>,
        rewards: Option<DevicePackedTargetBlock>,
        continuations: Option<DevicePackedTargetBlock>,
        continuation_convention: Option<ContinuationConvention>,
        metadata: TransitionMetadata,
    ) -> Self {
        Self {
            observations,
            actions,
            valid,
            action_schema,
            successors,
            rewards,
            continuations,
            continuation_convention,
            metadata,
        }
    }
}

/// Device values and host indices for one optional sparse target block.
///
/// The value tensor must have shape `[indices.len(), width]`; ingress checks its
/// shape and index ordering and range before readback, then checks finite values afterward.
#[derive(Debug)]
pub struct DevicePackedTargetBlock {
    indices: Vec<usize>,
    width: usize,
    values: Tensor<2>,
}

impl DevicePackedTargetBlock {
    /// Store host indices and a device value tensor for an optional sparse target.
    ///
    /// The tensor is expected to have shape `[indices.len(), width]`. Ingress checks
    /// that shape and index ordering and range before readback, then checks value finiteness;
    /// this constructor itself does not validate them.
    pub fn new(indices: Vec<usize>, width: usize, values: Tensor<2>) -> Self {
        Self {
            indices,
            width,
            values,
        }
    }
}

async fn read_target_block(
    field: &'static str,
    block: Option<DevicePackedTargetBlock>,
) -> Result<Option<PackedTargetBlock>, DataError> {
    match block {
        None => Ok(None),
        Some(block) => {
            let [rows, width] = block.values.dims();
            if rows != block.indices.len() || width != block.width {
                return Err(DataError::Shape {
                    field,
                    expected: vec![block.indices.len(), block.width],
                    actual: vec![rows, width],
                });
            }
            rows.checked_mul(width)
                .ok_or(DataError::DimensionOverflow { field })?;
            let values = readback(field, block.values).await?;
            Ok(Some(PackedTargetBlock::new(
                block.indices,
                block.width,
                values,
            )))
        }
    }
}

#[derive(Clone, Copy)]
struct DeviceTargetSpec<'a> {
    indices: &'a [usize],
    width: usize,
    values_len: usize,
}

fn device_target_spec<'a>(
    field: &'static str,
    block: Option<&'a DevicePackedTargetBlock>,
    rows: usize,
    expected_width: usize,
) -> Result<Option<DeviceTargetSpec<'a>>, DataError> {
    let Some(block) = block else {
        return Ok(None);
    };
    if block.width != expected_width {
        return Err(DataError::Shape {
            field,
            expected: vec![expected_width],
            actual: vec![block.width],
        });
    }
    let [target_rows, width] = block.values.dims();
    if target_rows != block.indices.len() || width != block.width {
        return Err(DataError::Shape {
            field,
            expected: vec![block.indices.len(), block.width],
            actual: vec![target_rows, width],
        });
    }
    target_rows
        .checked_mul(width)
        .ok_or(DataError::DimensionOverflow { field })?;
    let mut previous = None;
    for (offset, index) in block.indices.iter().copied().enumerate() {
        if index >= rows || previous.is_some_and(|prior| prior >= index) {
            return Err(DataError::InvalidValue {
                field: "packed_target.indices_sorted_unique_in_range",
                index: offset,
            });
        }
        previous = Some(index);
    }
    Ok(Some(DeviceTargetSpec {
        indices: &block.indices,
        width,
        values_len: target_rows * width,
    }))
}

/// Row, observation and action element counts for a dense batch, rejecting overflow.
fn check_dense_sizes(
    batch: usize,
    steps: usize,
    obs_dim: usize,
    action_dim: usize,
) -> Result<[usize; 3], DataError> {
    let rows = batch
        .checked_mul(steps)
        .ok_or(DataError::DimensionOverflow {
            field: "batch/steps",
        })?;
    let observations = rows
        .checked_mul(obs_dim)
        .ok_or(DataError::DimensionOverflow {
            field: "observations",
        })?;
    let actions = rows
        .checked_mul(action_dim)
        .ok_or(DataError::DimensionOverflow { field: "actions" })?;
    Ok([rows, observations, actions])
}

/// The checks device ingress runs before any readback: dense dimensions and layout,
/// metadata shapes, schema, continuation convention, packed block shapes and payload limits.
fn prevalidate_device(
    input: &DeviceTransitionDataInput,
    limits: DataLimits,
) -> Result<BatchShape, DataError> {
    let (shape, rows) = device_shape(input)?;
    validate_metadata_shapes(&input.metadata, rows)?;
    let schema = required_schema(input.action_schema.as_ref())?;
    validate_action_schema_metadata(schema, shape.action_dim)?;
    if input.continuations.is_some() && input.continuation_convention.is_none() {
        return Err(DataError::InvalidValue {
            field: "continuations.missing_convention",
            index: 0,
        });
    }
    enforce_device_data_limits(
        limits,
        shape,
        Some(schema),
        device_target_specs(input, rows, shape.obs_dim)?,
        &input.metadata,
    )?;
    Ok(shape)
}

/// Dense dimensions of device input, nonzero, overflow-free and consistently laid out,
/// with the row count.
fn device_shape(input: &DeviceTransitionDataInput) -> Result<(BatchShape, usize), DataError> {
    let [batch, steps, obs_dim] = input.observations.dims();
    let [action_batch, action_steps, action_dim] = input.actions.dims();
    let [mask_batch, mask_steps] = input.valid.dims();
    require_nonzero_dimensions(batch, steps, obs_dim)?;
    let [rows, _, _] = check_dense_sizes(batch, steps, obs_dim, action_dim)?;
    check_device_layout(
        [batch, steps, action_dim],
        [action_batch, action_steps],
        [mask_batch, mask_steps],
    )?;
    Ok((BatchShape::new(batch, steps, obs_dim, action_dim), rows))
}

fn device_target_specs(
    input: &DeviceTransitionDataInput,
    rows: usize,
    obs_dim: usize,
) -> Result<[Option<DeviceTargetSpec<'_>>; 3], DataError> {
    Ok([
        device_target_spec("successors", input.successors.as_ref(), rows, obs_dim)?,
        device_target_spec("rewards", input.rewards.as_ref(), rows, 1)?,
        device_target_spec("continuations", input.continuations.as_ref(), rows, 1)?,
    ])
}

/// Reads back successor, reward and continuation blocks, in that order.
async fn read_target_blocks(
    [successors, rewards, continuations]: [Option<DevicePackedTargetBlock>; 3],
) -> Result<[Option<PackedTargetBlock>; 3], DataError> {
    Ok([
        read_target_block("successors", successors).await?,
        read_target_block("rewards", rewards).await?,
        read_target_block("continuations", continuations).await?,
    ])
}

/// Device actions and validity share the observations' batch and step dimensions.
fn check_device_layout(
    [batch, steps, action_dim]: [usize; 3],
    [action_batch, action_steps]: [usize; 2],
    [mask_batch, mask_steps]: [usize; 2],
) -> Result<(), DataError> {
    if [action_batch, action_steps] != [batch, steps] {
        return Err(DataError::Shape {
            field: "actions",
            expected: vec![batch, steps, action_dim],
            actual: vec![action_batch, action_steps, action_dim],
        });
    }
    if [mask_batch, mask_steps] != [batch, steps] {
        return Err(DataError::Shape {
            field: "valid",
            expected: vec![batch, steps],
            actual: vec![mask_batch, mask_steps],
        });
    }
    Ok(())
}

/// Read-back validity values must be exactly 0 or 1.
fn valid_flags(values: Vec<f32>) -> Result<Vec<bool>, DataError> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| match value {
            0.0 => Ok(false),
            1.0 => Ok(true),
            _ => Err(DataError::InvalidValue {
                field: "valid",
                index,
            }),
        })
        .collect()
}

/// The action schema transition ingress requires.
fn required_schema(schema: Option<&ActionSchema>) -> Result<&ActionSchema, DataError> {
    schema.ok_or(DataError::InvalidValue {
        field: "missing action_schema",
        index: 0,
    })
}

/// Adds `count` to one footprint total, reporting overflow against `field`.
fn grow(total: &mut usize, count: usize, field: &'static str) -> Result<(), DataError> {
    *total = total
        .checked_add(count)
        .ok_or(DataError::DimensionOverflow { field })?;
    Ok(())
}

#[derive(Default)]
struct PayloadFootprint {
    floats: usize,
    booleans: usize,
    indices: usize,
    string_bytes: usize,
}

impl PayloadFootprint {
    fn add_floats(&mut self, count: usize) -> Result<(), DataError> {
        grow(&mut self.floats, count, "payload elements")
    }

    fn add_booleans(&mut self, count: usize) -> Result<(), DataError> {
        grow(&mut self.booleans, count, "payload elements")
    }

    fn add_indices(&mut self, count: usize) -> Result<(), DataError> {
        grow(&mut self.indices, count, "payload elements")
    }

    fn add_strings(&mut self, count: usize) -> Result<(), DataError> {
        grow(&mut self.string_bytes, count, "payload bytes")
    }

    fn enforce(self, limits: DataLimits) -> Result<(), DataError> {
        let elements = self
            .floats
            .checked_add(self.booleans)
            .and_then(|count| count.checked_add(self.indices))
            .ok_or(DataError::DimensionOverflow {
                field: "payload elements",
            })?;
        if elements > limits.max_elements {
            return Err(DataError::Limit {
                what: "transition payload elements",
            });
        }
        let bytes = self
            .floats
            .checked_mul(size_of::<f32>())
            .and_then(|count| count.checked_add(self.booleans))
            .and_then(|count| {
                self.indices
                    .checked_mul(size_of::<usize>())
                    .and_then(|indices| count.checked_add(indices))
            })
            .and_then(|count| count.checked_add(self.string_bytes))
            .ok_or(DataError::DimensionOverflow {
                field: "payload bytes",
            })?;
        if bytes > limits.max_bytes {
            return Err(DataError::Limit {
                what: "transition payload bytes",
            });
        }
        Ok(())
    }
}

fn add_schema_footprint(
    footprint: &mut PayloadFootprint,
    schema: Option<&ActionSchema>,
) -> Result<(), DataError> {
    match schema {
        Some(ActionSchema::DiscreteOneHot { .. }) | None => {}
        Some(ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            units,
            preprocessing,
        }) => {
            footprint.add_floats(lower_bounds.len())?;
            footprint.add_floats(upper_bounds.len())?;
            for unit in units {
                footprint.add_strings(unit.len())?;
            }
            footprint.add_strings(preprocessing.len())?;
        }
    }
    Ok(())
}

fn add_metadata_footprint(
    footprint: &mut PayloadFootprint,
    metadata: &TransitionMetadata,
) -> Result<(), DataError> {
    for values in [
        metadata.terminated.as_ref(),
        metadata.truncated.as_ref(),
        metadata.reset_before_current.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        footprint.add_booleans(values.len())?;
    }
    if let Some(dt) = &metadata.dt {
        footprint.add_floats(dt.len())?;
    }
    Ok(())
}

fn enforce_data_limits(limits: DataLimits, input: &TransitionDataInput) -> Result<(), DataError> {
    let mut footprint = PayloadFootprint::default();
    footprint.add_floats(input.observations.len())?;
    footprint.add_floats(input.actions.len())?;
    footprint.add_booleans(input.valid.len())?;
    for block in [
        input.successors.as_ref(),
        input.rewards.as_ref(),
        input.continuations.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        footprint.add_floats(block.values.len())?;
        footprint.add_indices(block.indices.len())?;
    }
    add_schema_footprint(&mut footprint, input.action_schema.as_ref())?;
    add_metadata_footprint(&mut footprint, &input.metadata)?;
    footprint.enforce(limits)
}

fn enforce_device_data_limits(
    limits: DataLimits,
    shape: BatchShape,
    schema: Option<&ActionSchema>,
    targets: [Option<DeviceTargetSpec<'_>>; 3],
    metadata: &TransitionMetadata,
) -> Result<(), DataError> {
    let mut footprint = device_dense_footprint(shape)?;
    for target in targets.into_iter().flatten() {
        add_device_target_footprint(&mut footprint, target)?;
    }
    add_schema_footprint(&mut footprint, schema)?;
    add_metadata_footprint(&mut footprint, metadata)?;
    footprint.enforce(limits)
}

/// Footprint of the dense device tensors read back as floats: observations, actions and
/// validity.
fn device_dense_footprint(shape: BatchShape) -> Result<PayloadFootprint, DataError> {
    let [rows, observations, actions] =
        check_dense_sizes(shape.batch, shape.steps, shape.obs_dim, shape.action_dim)?;
    let mut footprint = PayloadFootprint {
        floats: observations,
        ..PayloadFootprint::default()
    };
    footprint.add_floats(actions)?;
    // Device validity is read back as F32 before host boolean validation.
    footprint.add_floats(rows)?;
    Ok(footprint)
}

/// Counts one packed device target after confirming its value count matches its indices
/// and width.
fn add_device_target_footprint(
    footprint: &mut PayloadFootprint,
    target: DeviceTargetSpec<'_>,
) -> Result<(), DataError> {
    let expected_values =
        target
            .indices
            .len()
            .checked_mul(target.width)
            .ok_or(DataError::DimensionOverflow {
                field: "packed targets",
            })?;
    if expected_values != target.values_len {
        return Err(DataError::Shape {
            field: "packed targets",
            expected: vec![target.indices.len(), target.width],
            actual: vec![target.values_len],
        });
    }
    footprint.add_floats(target.values_len)?;
    footprint.add_indices(target.indices.len())
}

impl TryFrom<TransitionDataInput> for ValidatedTransitionBatch {
    type Error = DataError;

    fn try_from(input: TransitionDataInput) -> Result<Self, Self::Error> {
        Self::try_from_with_limits(input, DataLimits::default())
    }
}

/// Reject the first zero among a transition batch's required dimensions, in the order batch,
/// steps, observation width, naming that dimension: `expected [1]` means at least one.
fn require_nonzero_dimensions(batch: usize, steps: usize, obs_dim: usize) -> Result<(), DataError> {
    match [("batch", batch), ("steps", steps), ("obs_dim", obs_dim)]
        .into_iter()
        .find(|(_, value)| *value == 0)
    {
        Some((field, _)) => Err(DataError::Shape {
            field,
            expected: vec![1],
            actual: vec![0],
        }),
        None => Ok(()),
    }
}

impl ValidatedTransitionBatch {
    /// Validate host-owned transition data under explicit payload limits.
    ///
    /// Nonzero dimensions and dense observation, action, and validity column shapes are checked
    /// before payload limits. Finite-value checks follow limits; schema, metadata, padding, and
    /// packed-target checks follow too and may also return shape errors.
    pub fn try_from_with_limits(
        input: TransitionDataInput,
        limits: DataLimits,
    ) -> Result<Self, DataError> {
        let BatchShape {
            batch: b,
            steps: t,
            obs_dim,
            action_dim,
        } = input.shape;
        let rows = validate_dense_payload(&input, limits)?;
        validate_actions(&input, action_dim)?;
        validate_right_padding(&input.valid, b, t)?;
        validate_episode_metadata(&input.metadata, &input.valid, b, t, rows)?;
        validate_dt(input.metadata.dt.as_deref(), &input.valid, rows)?;
        validate_packed_targets(&input, rows, obs_dim)?;
        validate_continuations(&input)?;
        Ok(Self(input))
    }
}

/// Dense lengths, payload limits and finiteness; returns the row count.
fn validate_dense_payload(
    input: &TransitionDataInput,
    limits: DataLimits,
) -> Result<usize, DataError> {
    let BatchShape {
        batch,
        steps,
        obs_dim,
        action_dim,
    } = input.shape;
    require_nonzero_dimensions(batch, steps, obs_dim)?;
    let [rows, obs_size, action_size] = check_dense_sizes(batch, steps, obs_dim, action_dim)?;
    validate::shape("observations", vec![input.observations.len()], &[obs_size])?;
    validate::shape("actions", vec![input.actions.len()], &[action_size])?;
    validate::shape("valid", vec![input.valid.len()], &[rows])?;
    enforce_data_limits(limits, input)?;
    validate::finite("observations", &input.observations)?;
    validate::finite("actions", &input.actions)?;
    Ok(rows)
}

/// Successor, reward and continuation blocks align with valid rows.
fn validate_packed_targets(
    input: &TransitionDataInput,
    rows: usize,
    obs_dim: usize,
) -> Result<(), DataError> {
    validate_packed_target(
        "successors",
        input.successors.as_ref(),
        rows,
        obs_dim,
        &input.valid,
    )?;
    validate_packed_target("rewards", input.rewards.as_ref(), rows, 1, &input.valid)?;
    validate_packed_target(
        "continuations",
        input.continuations.as_ref(),
        rows,
        1,
        &input.valid,
    )?;
    Ok(())
}

/// The action schema is present and matches `action_dim`, and valid rows' actions obey it.
fn validate_actions(input: &TransitionDataInput, action_dim: usize) -> Result<(), DataError> {
    let schema = required_schema(input.action_schema.as_ref())?;
    validate_action_schema_metadata(schema, action_dim)?;
    validate_action_values(schema, &input.actions, &input.valid, action_dim)
}

/// Valid rows of a one-hot schema hold exactly one 1 and otherwise 0; valid rows of a
/// continuous schema stay within its bounds.
fn validate_action_values(
    schema: &ActionSchema,
    actions: &[f32],
    valid: &[bool],
    action_dim: usize,
) -> Result<(), DataError> {
    match schema {
        ActionSchema::DiscreteOneHot { .. } => validate_one_hot_actions(actions, valid, action_dim),
        ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            ..
        } => validate_bounded_actions(actions, valid, action_dim, lower_bounds, upper_bounds),
    }
}

fn validate_one_hot_actions(
    actions: &[f32],
    valid: &[bool],
    action_dim: usize,
) -> Result<(), DataError> {
    for (row, is_valid) in valid.iter().copied().enumerate() {
        if !is_valid {
            continue;
        }
        let start = row
            .checked_mul(action_dim)
            .ok_or(DataError::DimensionOverflow { field: "actions" })?;
        let action = &actions[start..start + action_dim];
        if action.iter().any(|x| *x != 0.0 && *x != 1.0)
            || action.iter().filter(|x| **x == 1.0).count() != 1
        {
            return Err(DataError::InvalidValue {
                field: "actions.one_hot",
                index: start,
            });
        }
    }
    Ok(())
}

fn validate_bounded_actions(
    actions: &[f32],
    valid: &[bool],
    action_dim: usize,
    lower_bounds: &[f32],
    upper_bounds: &[f32],
) -> Result<(), DataError> {
    for (row, is_valid) in valid.iter().copied().enumerate() {
        if !is_valid {
            continue;
        }
        for dim in 0..action_dim {
            let index = row
                .checked_mul(action_dim)
                .and_then(|x| x.checked_add(dim))
                .ok_or(DataError::DimensionOverflow { field: "actions" })?;
            let value = actions[index];
            if value < lower_bounds[dim] || value > upper_bounds[dim] {
                return Err(DataError::InvalidValue {
                    field: "actions.out_of_bounds",
                    index,
                });
            }
        }
    }
    Ok(())
}

/// New transition data is right padded: no valid step follows padding within a sample.
/// Compatibility `ValidatedBatch` keeps its historical shared-mask semantics and
/// deliberately skips this rule.
fn validate_right_padding(valid: &[bool], batch: usize, steps: usize) -> Result<(), DataError> {
    for sample in 0..batch {
        let start = sample
            .checked_mul(steps)
            .ok_or(DataError::DimensionOverflow { field: "valid" })?;
        let mut saw_padding = false;
        for step in 0..steps {
            let index = start
                .checked_add(step)
                .ok_or(DataError::DimensionOverflow { field: "valid" })?;
            if valid[index] && saw_padding {
                return Err(DataError::InvalidValue {
                    field: "valid.interior_hole",
                    index,
                });
            }
            if !valid[index] {
                saw_padding = true;
            }
        }
    }
    Ok(())
}

/// Episode boundaries are all present or all absent, sized to the batch, and every
/// valid boundary followed by a valid step resets that step.
fn validate_episode_metadata(
    metadata: &TransitionMetadata,
    valid: &[bool],
    batch: usize,
    steps: usize,
    rows: usize,
) -> Result<(), DataError> {
    let Some([terminated, truncated, reset]) = episode_boundaries(metadata, rows)? else {
        return Ok(());
    };
    let boundaries = EpisodeBoundaries {
        valid,
        terminated,
        truncated,
        reset,
    };
    for sample in 0..batch {
        let start = sample
            .checked_mul(steps)
            .ok_or(DataError::DimensionOverflow {
                field: "episode_metadata",
            })?;
        for step in 0..steps.saturating_sub(1) {
            let index = start
                .checked_add(step)
                .ok_or(DataError::DimensionOverflow {
                    field: "episode_metadata",
                })?;
            boundaries.check_reset_after(index)?;
        }
    }
    Ok(())
}

struct EpisodeBoundaries<'a> {
    valid: &'a [bool],
    terminated: &'a [bool],
    truncated: &'a [bool],
    reset: &'a [bool],
}

impl EpisodeBoundaries<'_> {
    /// A valid boundary at `index` followed by a valid step must reset that step.
    fn check_reset_after(&self, index: usize) -> Result<(), DataError> {
        let next = index.checked_add(1).ok_or(DataError::DimensionOverflow {
            field: "episode_metadata",
        })?;
        if self.valid[index]
            && self.valid[next]
            && (self.terminated[index] || self.truncated[index])
            && !self.reset[next]
        {
            return Err(DataError::InvalidValue {
                field: "episode_metadata.missing_reset_after_boundary",
                index: next,
            });
        }
        Ok(())
    }
}

/// Optional step durations are sized to the batch and finite and positive on valid rows.
fn validate_dt(dt: Option<&[f32]>, valid: &[bool], rows: usize) -> Result<(), DataError> {
    let Some(dt) = dt else {
        return Ok(());
    };
    validate::shape("dt", vec![dt.len()], &[rows])?;
    for (index, is_valid) in valid.iter().copied().enumerate() {
        if is_valid && (!dt[index].is_finite() || dt[index] <= 0.0) {
            return Err(DataError::InvalidValue { field: "dt", index });
        }
    }
    Ok(())
}

fn validate_action_schema_metadata(
    schema: &ActionSchema,
    action_dim: usize,
) -> Result<(), DataError> {
    validate::shape("action_schema", vec![schema.width()], &[action_dim])?;
    match schema {
        ActionSchema::DiscreteOneHot { cardinality } if *cardinality == 0 => {
            Err(DataError::InvalidValue {
                field: "action_schema.cardinality",
                index: 0,
            })
        }
        ActionSchema::DiscreteOneHot { .. } => Ok(()),
        ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            units,
            preprocessing,
        } => {
            validate_schema_columns(lower_bounds, upper_bounds, units.len(), action_dim)?;
            validate_schema_labels(units, preprocessing)?;
            validate_bound_order(lower_bounds, upper_bounds, action_dim)
        }
    }
}

/// A continuous schema has one finite lower bound, one finite upper bound and one unit per
/// action dimension. Lengths are checked before values.
fn validate_schema_columns(
    lower_bounds: &[f32],
    upper_bounds: &[f32],
    unit_count: usize,
    action_dim: usize,
) -> Result<(), DataError> {
    validate::shape(
        "action_schema.lower_bounds",
        vec![lower_bounds.len()],
        &[action_dim],
    )?;
    validate::shape(
        "action_schema.upper_bounds",
        vec![upper_bounds.len()],
        &[action_dim],
    )?;
    validate::shape("action_schema.units", vec![unit_count], &[action_dim])?;
    validate::finite("action_schema.lower_bounds", lower_bounds)?;
    validate::finite("action_schema.upper_bounds", upper_bounds)
}

/// A continuous schema names its preprocessing and every unit with non-blank text.
fn validate_schema_labels(units: &[String], preprocessing: &str) -> Result<(), DataError> {
    if preprocessing.trim().is_empty() || units.iter().any(|unit| unit.trim().is_empty()) {
        return Err(DataError::InvalidValue {
            field: "action_schema.preprocessing_or_units",
            index: 0,
        });
    }
    Ok(())
}

/// No lower bound exceeds its upper bound; the first inverted dimension is reported.
fn validate_bound_order(
    lower_bounds: &[f32],
    upper_bounds: &[f32],
    action_dim: usize,
) -> Result<(), DataError> {
    for dim in 0..action_dim {
        if lower_bounds[dim] > upper_bounds[dim] {
            return Err(DataError::InvalidValue {
                field: "action_schema.bounds",
                index: dim,
            });
        }
    }
    Ok(())
}

fn validate_packed_target(
    field: &'static str,
    block: Option<&PackedTargetBlock>,
    rows: usize,
    expected_width: usize,
    valid: &[bool],
) -> Result<(), DataError> {
    let Some(block) = block else {
        return Ok(());
    };
    if block.width != expected_width {
        return Err(DataError::Shape {
            field,
            expected: vec![expected_width],
            actual: vec![block.width],
        });
    }
    let value_count = block
        .indices
        .len()
        .checked_mul(block.width)
        .ok_or(DataError::DimensionOverflow { field })?;
    validate::shape(field, vec![block.values.len()], &[value_count])?;
    validate::finite(field, &block.values)?;
    let mut previous = None;
    for (offset, index) in block.indices.iter().copied().enumerate() {
        if index >= rows || previous.is_some_and(|prior| prior >= index) {
            return Err(DataError::InvalidValue {
                field: "packed_target.indices_sorted_unique_in_range",
                index: offset,
            });
        }
        if !valid[index] {
            return Err(DataError::InvalidValue {
                field: "packed_target.index_on_valid_transition",
                index: offset,
            });
        }
        previous = Some(index);
    }
    Ok(())
}

fn validate_continuations(input: &TransitionDataInput) -> Result<(), DataError> {
    let Some(block) = input.continuations.as_ref() else {
        return Ok(());
    };
    let Some(convention) = input.continuation_convention else {
        return Err(DataError::InvalidValue {
            field: "continuations.missing_convention",
            index: 0,
        });
    };
    let terminated = input.metadata.terminated.as_deref();
    let truncated = input.metadata.truncated.as_deref();
    for (packed_row, transition) in block.indices.iter().copied().enumerate() {
        let target = block.values[packed_row];
        if target != 0.0 && target != 1.0 {
            return Err(DataError::InvalidValue {
                field: "continuations.binary_target",
                index: packed_row,
            });
        }
        let terminated = terminated.is_some_and(|values| values[transition]);
        let truncated = truncated.is_some_and(|values| values[transition]);
        let expected = if terminated {
            Some(0.0)
        } else if truncated {
            Some(match convention {
                ContinuationConvention::BootstrapAtTruncation => 1.0,
                ContinuationConvention::EpisodeEndAtTruncation => 0.0,
            })
        } else {
            None
        };
        if expected.is_some_and(|expected| target != expected) {
            return Err(DataError::InvalidValue {
                field: "continuations.boundary_target_mismatch",
                index: packed_row,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        ActionSchema, BatchShape, DataLimits, DeviceTargetSpec, TransitionBatchInput,
        TransitionMetadata, ValidatedBatch, enforce_device_data_limits,
        validate_action_schema_metadata,
    };
    use crate::error::DataError;

    /// Shape, column names and column lengths of the compatibility batch `columns` builds.
    const SHAPE: [usize; 4] = [1, 2, 3, 2];
    const COLUMNS: [&str; 5] = ["observations", "actions", "rewards", "continues", "mask"];
    const LENGTHS: [usize; 5] = [6, 4, 2, 2, 2];

    fn columns() -> [Vec<f32>; 5] {
        [
            vec![0.25; 6],
            vec![0.5; 4],
            vec![-1.0; 2],
            vec![1.0, 0.0],
            vec![-0.0, 1.0],
        ]
    }

    fn batch(shape: [usize; 4], columns: [Vec<f32>; 5]) -> Result<ValidatedBatch, DataError> {
        let [batch, steps, obs_dim, action_dim] = shape;
        let [observations, actions, rewards, continues, mask] = columns;
        ValidatedBatch::try_from(TransitionBatchInput::new(
            BatchShape::new(batch, steps, obs_dim, action_dim),
            observations,
            actions,
            rewards,
            continues,
            mask,
        ))
    }

    fn shape_error(field: &'static str, expected: &[usize], actual: &[usize]) -> DataError {
        DataError::Shape {
            field,
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        }
    }

    #[test]
    fn batch_dimension_errors_name_the_first_failing_check() {
        // A zero observation width is reported before any size is computed.
        for shape in [[1, 2, 0, 2], [0, 0, 0, 0], [usize::MAX, 2, 0, 1]] {
            assert_eq!(
                batch(shape, columns()).err(),
                Some(shape_error("obs_dim", &[1], &[0])),
                "{shape:?}"
            );
        }
        // A row count that overflows is reported against observations, the first column it sizes.
        for (shape, field) in [
            ([usize::MAX, 2, 1, 1], "observations"),
            ([usize::MAX, 2, 1, 0], "observations"),
            ([1, 2, usize::MAX, usize::MAX], "observations"),
            ([1, 2, 1, usize::MAX], "actions"),
        ] {
            assert_eq!(
                batch(shape, columns()).err(),
                Some(DataError::DimensionOverflow { field }),
                "{shape:?}"
            );
        }
        // Column lengths come before the batch and step counts, which then need empty columns.
        assert_eq!(
            batch([0, 2, 3, 2], columns()).err(),
            Some(shape_error("observations", &[0], &[6]))
        );
        for shape in [[0, 2, 3, 2], [2, 0, 3, 2], [0, 0, 3, 2]] {
            assert_eq!(
                batch(shape, std::array::from_fn(|_| Vec::new())).err(),
                Some(shape_error("batch/steps", &[1], &[0])),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn batch_columns_are_checked_in_order_for_length_then_finiteness_then_binary_values() {
        let accepted = batch(SHAPE, columns()).expect("the base batch is valid");
        assert_eq!(accepted.continues(), &[1.0, 0.0]);
        assert_eq!(accepted.mask(), &[-0.0, 1.0]);
        for (first, (name, len)) in COLUMNS.into_iter().zip(LENGTHS).enumerate() {
            // Every column from `first` on is one value short; the others hold a NaN.
            let mut short = columns();
            for column in &mut short[..first] {
                column[0] = f32::NAN;
            }
            for column in &mut short[first..] {
                column.pop();
            }
            assert_eq!(
                batch(SHAPE, short).err(),
                Some(shape_error(name, &[len], &[len - 1])),
                "{name} length"
            );
            // Every column from `first` on ends in an infinity; continuations are not binary.
            let mut infinite = columns();
            infinite[3][0] = 0.5;
            for column in &mut infinite[first..] {
                let last = column.len() - 1;
                column[last] = f32::INFINITY;
            }
            assert_eq!(
                batch(SHAPE, infinite).err(),
                Some(DataError::NonFinite {
                    field: name,
                    index: len - 1
                }),
                "{name} finiteness"
            );
        }
        let mut soft = columns();
        soft[4][0] = 0.5;
        assert_eq!(
            batch(SHAPE, soft.clone()).err(),
            Some(DataError::InvalidValue {
                field: "mask",
                index: 0
            })
        );
        soft[3][1] = 2.0;
        assert_eq!(
            batch(SHAPE, soft).err(),
            Some(DataError::InvalidValue {
                field: "continues",
                index: 1
            })
        );
    }

    fn device_limits(
        shape: [usize; 4],
        targets: [Option<DeviceTargetSpec<'_>>; 3],
        limits: DataLimits,
    ) -> Result<(), DataError> {
        let [batch, steps, obs_dim, action_dim] = shape;
        enforce_device_data_limits(
            limits,
            BatchShape::new(batch, steps, obs_dim, action_dim),
            Some(&ActionSchema::DiscreteOneHot {
                cardinality: action_dim,
            }),
            targets,
            &TransitionMetadata::default(),
        )
    }

    #[test]
    fn device_limits_report_dense_overflow_in_column_order() {
        for (shape, field) in [
            ([usize::MAX, 2, usize::MAX, usize::MAX], "batch/steps"),
            ([1, 2, usize::MAX, usize::MAX], "observations"),
            ([1, 2, 1, usize::MAX], "actions"),
            // Each count fits, but not observations plus actions, or those plus validity.
            ([1, 1, usize::MAX, 1], "payload elements"),
            ([1, 1, usize::MAX - 1, 1], "payload elements"),
        ] {
            assert_eq!(
                device_limits(shape, [None; 3], DataLimits::default()),
                Err(DataError::DimensionOverflow { field }),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn device_limits_check_then_count_each_packed_target() {
        let indices = [0, 1];
        let spec = |width, values_len| {
            Some(DeviceTargetSpec {
                indices: &indices,
                width,
                values_len,
            })
        };
        let unlimited = DataLimits::default();
        assert_eq!(
            device_limits(SHAPE, [None, spec(usize::MAX, 0), None], unlimited),
            Err(DataError::DimensionOverflow {
                field: "packed targets"
            })
        );
        assert_eq!(
            device_limits(SHAPE, [None, None, spec(3, 5)], unlimited),
            Err(shape_error("packed targets", &[2, 3], &[5]))
        );
        assert_eq!(
            device_limits(SHAPE, [spec(3, 7), spec(usize::MAX, 0), None], unlimited),
            Err(shape_error("packed targets", &[2, 3], &[7]))
        );
        // Twelve dense floats with validity, eight target floats and four target indices.
        let targets = [spec(3, 6), spec(1, 2), None];
        let bytes = 20 * size_of::<f32>() + 4 * size_of::<usize>();
        assert_eq!(
            device_limits(SHAPE, targets, DataLimits::new(24, bytes)),
            Ok(())
        );
        assert_eq!(
            device_limits(SHAPE, targets, DataLimits::new(23, bytes)),
            Err(DataError::Limit {
                what: "transition payload elements"
            })
        );
        assert_eq!(
            device_limits(SHAPE, targets, DataLimits::new(24, bytes - 1)),
            Err(DataError::Limit {
                what: "transition payload bytes"
            })
        );
    }

    fn continuous(
        lower: &[f32],
        upper: &[f32],
        units: &[&str],
        preprocessing: &str,
    ) -> ActionSchema {
        ActionSchema::Continuous {
            lower_bounds: lower.to_vec(),
            upper_bounds: upper.to_vec(),
            units: units.iter().map(|unit| (*unit).to_owned()).collect(),
            preprocessing: preprocessing.to_owned(),
        }
    }

    #[test]
    fn action_schema_metadata_reports_the_first_failing_check() {
        let invalid = |field, index| Err(DataError::InvalidValue { field, index });
        let non_finite = |field, index| Err(DataError::NonFinite { field, index });
        let metres = ["m", "m"];
        let cases = [
            (
                ActionSchema::DiscreteOneHot { cardinality: 3 },
                2,
                Err(shape_error("action_schema", &[2], &[3])),
            ),
            (
                ActionSchema::DiscreteOneHot { cardinality: 0 },
                0,
                invalid("action_schema.cardinality", 0),
            ),
            (ActionSchema::DiscreteOneHot { cardinality: 2 }, 2, Ok(())),
            // The schema width is the lower bounds' length; it is checked before the other columns.
            (
                continuous(&[0.0], &[1.0, 1.0, 1.0], &["m"; 3], "identity"),
                2,
                Err(shape_error("action_schema", &[2], &[1])),
            ),
            (
                continuous(&[0.0, f32::NAN], &[1.0], &["m"], " "),
                2,
                Err(shape_error("action_schema.upper_bounds", &[2], &[1])),
            ),
            (
                continuous(&[f32::NAN, 0.0], &[1.0, 1.0], &["m"], "identity"),
                2,
                Err(shape_error("action_schema.units", &[2], &[1])),
            ),
            (
                continuous(&[0.0, f32::NAN], &[f32::INFINITY, 1.0], &metres, " "),
                2,
                non_finite("action_schema.lower_bounds", 1),
            ),
            (
                continuous(&[0.0, 0.0], &[1.0, f32::INFINITY], &metres, " "),
                2,
                non_finite("action_schema.upper_bounds", 1),
            ),
            (
                continuous(&[1.0, 1.0], &[0.0, 0.0], &metres, " \t"),
                2,
                invalid("action_schema.preprocessing_or_units", 0),
            ),
            (
                continuous(&[1.0, 1.0], &[0.0, 0.0], &["m", " "], "identity"),
                2,
                invalid("action_schema.preprocessing_or_units", 0),
            ),
            // Equal bounds are accepted; the first inverted pair is reported.
            (
                continuous(&[0.0, 2.0], &[0.0, 1.0], &metres, "identity"),
                2,
                invalid("action_schema.bounds", 1),
            ),
            (
                continuous(&[1.0, 2.0], &[0.0, 1.0], &metres, "identity"),
                2,
                invalid("action_schema.bounds", 0),
            ),
            (
                continuous(&[-1.0, 0.0], &[1.0, 0.0], &metres, "identity"),
                2,
                Ok(()),
            ),
            (continuous(&[], &[], &[], "identity"), 0, Ok(())),
        ];
        for (schema, action_dim, expected) in cases {
            assert_eq!(
                validate_action_schema_metadata(&schema, action_dim),
                expected,
                "{schema:?} with action width {action_dim}"
            );
        }
    }

    #[cfg(feature = "flex")]
    mod device {
        use std::task::{Context, Poll, Waker};

        use burn::tensor::{Device, Tensor, TensorData};

        use super::{DataError, ValidatedBatch, shape_error};
        use crate::data::DeviceTransitionBatchInput;

        /// Flex readbacks resolve without a wake, so polling in a loop is enough.
        fn block_on<F: Future>(future: F) -> F::Output {
            let mut future = std::pin::pin!(future);
            let mut context = Context::from_waker(Waker::noop());
            loop {
                if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
                    return output;
                }
                std::thread::yield_now();
            }
        }

        fn zeros<const D: usize>(dims: [usize; D], device: &Device) -> Tensor<D> {
            let values = vec![0.0f32; dims.iter().product()];
            Tensor::from_data(TensorData::new(values, dims), device)
        }

        /// Validates zero tensors shaped as observations, actions, rewards, continuations, mask.
        fn device_batch(
            dense: [[usize; 3]; 4],
            mask: [usize; 2],
        ) -> Result<ValidatedBatch, DataError> {
            let device = Device::flex();
            let [observations, actions, rewards, continues] =
                dense.map(|dims| zeros(dims, &device));
            block_on(ValidatedBatch::try_from_device(
                DeviceTransitionBatchInput::new(
                    observations,
                    actions,
                    rewards,
                    continues,
                    zeros(mask, &device),
                ),
            ))
        }

        #[test]
        fn device_batch_dimensions_are_checked_in_order_before_readback() {
            let accepted = device_batch([[1, 2, 4], [1, 2, 2], [1, 2, 1], [1, 2, 1]], [1, 2])
                .expect("matching dimensions are valid");
            assert_eq!(
                [
                    accepted.batch_size(),
                    accepted.steps(),
                    accepted.obs_dim(),
                    accepted.action_dim()
                ],
                [1, 2, 4, 2]
            );
            let cases = [
                // An empty batch or sequence is reported before a zero observation width.
                (
                    [[0, 2, 0], [0, 2, 2], [0, 2, 1], [0, 2, 1]],
                    [0, 2],
                    shape_error("batch/steps", &[1], &[0]),
                ),
                (
                    [[2, 0, 4], [2, 0, 2], [2, 0, 1], [2, 0, 1]],
                    [2, 0],
                    shape_error("batch/steps", &[1], &[0]),
                ),
                // A zero observation width is reported before any layout mismatch.
                (
                    [[1, 2, 0], [1, 2, 2], [1, 2, 1], [1, 2, 1]],
                    [1, 2],
                    shape_error("obs_dim", &[1], &[0]),
                ),
                (
                    [[1, 2, 0], [1, 1, 2], [1, 2, 1], [1, 2, 1]],
                    [1, 2],
                    shape_error("obs_dim", &[1], &[0]),
                ),
                // Layout mismatches are reported in the order actions, rewards, continues, mask.
                (
                    [[1, 2, 4], [1, 1, 2], [1, 2, 2], [1, 2, 1]],
                    [1, 2],
                    shape_error("actions", &[1, 2, 2], &[1, 1, 2]),
                ),
                (
                    [[1, 2, 4], [1, 2, 2], [1, 2, 2], [1, 1, 1]],
                    [1, 2],
                    shape_error("rewards", &[1, 2, 1], &[1, 2, 2]),
                ),
                (
                    [[1, 2, 4], [1, 2, 2], [1, 2, 1], [1, 1, 1]],
                    [2, 1],
                    shape_error("continues", &[1, 2, 1], &[1, 1, 1]),
                ),
                (
                    [[1, 2, 4], [1, 2, 2], [1, 2, 1], [1, 2, 1]],
                    [2, 1],
                    shape_error("mask", &[1, 2], &[2, 1]),
                ),
            ];
            for (dense, mask, expected) in cases {
                assert_eq!(
                    device_batch(dense, mask).err(),
                    Some(expected),
                    "{dense:?} with mask {mask:?}"
                );
            }
        }

        #[test]
        fn device_batch_size_overflow_is_reported_before_layout() {
            // An empty action tensor can carry a width whose product with the rows overflows.
            assert_eq!(
                device_batch(
                    [[1, 2, 4], [0, 0, usize::MAX], [1, 2, 1], [1, 2, 1]],
                    [1, 2]
                )
                .err(),
                Some(DataError::DimensionOverflow { field: "actions" })
            );
        }
    }
}

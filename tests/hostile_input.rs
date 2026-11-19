//! Deterministic hostile-input sweeps over the checkpoint and batch-ingress parsers.
//!
//! Every case must return a value or a typed error, never panic. The checkpoint fixtures pin
//! the weights, the model revision and the optimizer parameter IDs, so each mutation, and so
//! each accepted and rejected count, depends only on the seed and the enabled features.

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use std::collections::BTreeMap;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use std::ops::Range;
use std::panic;
use std::panic::AssertUnwindSafe;

#[cfg(all(feature = "checkpoint", feature = "flex"))]
use burn::tensor::Device;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use burn_pack::Bytes;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use burn_pack::Reader;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use burn_pack::Scalar;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use burn_pack::Tensor;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use burn_pack::Writer;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use safetensors::SafeTensors;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use serde_json::Map;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use serde_json::Value;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use serde_json::json;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::config::Field;
use world_model::data::{
    ActionSchema, BatchShape, ContinuationConvention, DataLimits, PackedTargetBlock,
    TransitionBatchInput, TransitionDataInput, TransitionMetadata, ValidatedBatch,
    ValidatedTransitionBatch,
};
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::dynamics::ConfigInput;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::dynamics::Fitter;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::dynamics::Init;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::dynamics::Model;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::dynamics::Noise;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::dynamics::NoiseKey;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::dynamics::Recipe;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::dynamics::ResolvedConfig;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::dynamics::StreamId;
use world_model::error::DataError;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::error::SnapshotError;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::snapshot::ACCEPTED_INFERENCE_PRODUCERS;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
use world_model::snapshot::Checkpoint;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::snapshot::RngSnapshot;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::snapshot::SnapshotLimits;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::snapshot::StreamCursor;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::snapshot::TrainerCheckpoint;
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
use world_model::snapshot::TrainerStream;

const SEED: u64 = 0x0054_5eed;

/// `SplitMix64`: a few lines, no dependency, and the same sequence on every target.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An index in `0..n`; `n` must be nonzero.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

#[derive(Default)]
struct Tally {
    cases: usize,
    accepted: usize,
    rejected: usize,
}

impl Tally {
    fn count(&mut self, accepted: bool) {
        self.cases += 1;
        if accepted {
            self.accepted += 1;
        } else {
            self.rejected += 1;
        }
    }

    fn report(&self, name: &str) {
        println!(
            "hostile_input {name} cases={} accepted={} rejected={}",
            self.cases, self.accepted, self.rejected
        );
    }
}

/// Runs one case and fails the test, naming the case, if the case panics.
fn run_case<T>(index: usize, kind: &str, case: impl FnOnce() -> T) -> T {
    panic::catch_unwind(AssertUnwindSafe(case)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".to_owned());
        panic!("case {index} ({kind}) panicked: {message}")
    })
}

/// `2^(usize::BITS / 2)`: its square overflows `usize`, while `(HALF - 1)^2` is representable
/// but far beyond any allocation, so an eager allocation from a declared shape would abort.
const HALF: usize = 1 << (usize::BITS / 2);
const HOSTILE_DIMS: [usize; 8] = [
    0,
    1,
    3,
    HALF - 1,
    HALF,
    HALF + 1,
    isize::MAX as usize,
    usize::MAX,
];
const HOSTILE_FLOATS: [f32; 10] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    0.5,
    2.0,
    -1.0,
    f32::MAX,
    f32::MIN,
    f32::from_bits(1),
];
const LEGACY_FIELDS: [&str; 5] = ["observations", "actions", "rewards", "continues", "mask"];

/// Column lengths a legacy shape requires, when every column is small enough to allocate.
fn legacy_lengths(shape: [usize; 4]) -> Option<[usize; 5]> {
    let [batch, steps, obs_dim, action_dim] = shape;
    let rows = batch.checked_mul(steps)?;
    let lengths = [
        rows.checked_mul(obs_dim)?,
        rows.checked_mul(action_dim)?,
        rows,
        rows,
        rows,
    ];
    lengths.iter().all(|len| *len <= 4096).then_some(lengths)
}

fn legacy_columns(lengths: [usize; 5]) -> [Vec<f32>; 5] {
    let fill = [0.25, 0.5, -1.0, 1.0, 1.0];
    std::array::from_fn(|field| vec![fill[field]; lengths[field]])
}

struct LegacyCase {
    kind: &'static str,
    shape: [usize; 4],
    columns: [Vec<f32>; 5],
    expected: Option<DataError>,
}

fn legacy_cases(rng: &mut SplitMix64) -> Vec<LegacyCase> {
    let base = [2, 3, 4, 2];
    let base_lengths = legacy_lengths(base).expect("base legacy shape fits limits");
    let mut cases = Vec::new();
    for dim in 0..4 {
        for size in HOSTILE_DIMS {
            let mut shape = base;
            shape[dim] = size;
            let lengths = legacy_lengths(shape).unwrap_or(base_lengths);
            cases.push(LegacyCase {
                kind: "dimension",
                shape,
                columns: legacy_columns(lengths),
                expected: None,
            });
        }
    }
    for field in 0..5 {
        let len = base_lengths[field];
        for adjusted in [0, len - 1, len + 1, 2 * len] {
            let mut lengths = base_lengths;
            lengths[field] = adjusted;
            cases.push(LegacyCase {
                kind: "length",
                shape: base,
                columns: legacy_columns(lengths),
                expected: None,
            });
        }
    }
    for (field, name) in LEGACY_FIELDS.into_iter().enumerate() {
        for value in HOSTILE_FLOATS {
            let mut columns = legacy_columns(base_lengths);
            let index = rng.below(columns[field].len());
            columns[field][index] = value;
            let expected = if !value.is_finite() {
                Some(DataError::NonFinite { field: name, index })
            } else if (name == "continues" || name == "mask") && value != 0.0 && value != 1.0 {
                Some(DataError::InvalidValue { field: name, index })
            } else {
                None
            };
            cases.push(LegacyCase {
                kind: "value",
                shape: base,
                columns,
                expected,
            });
        }
    }
    for _ in 0..240 {
        let shape = std::array::from_fn(|_| {
            if rng.below(3) == 0 {
                rng.pick(&HOSTILE_DIMS)
            } else {
                1 + rng.below(3)
            }
        });
        let mut lengths = legacy_lengths(shape).unwrap_or(base_lengths);
        if rng.below(4) == 0 {
            lengths[rng.below(5)] = rng.below(8);
        }
        let mut columns = legacy_columns(lengths);
        for _ in 0..rng.below(3) {
            let field = rng.below(5);
            if !columns[field].is_empty() {
                let index = rng.below(columns[field].len());
                columns[field][index] = rng.pick(&HOSTILE_FLOATS);
            }
        }
        cases.push(LegacyCase {
            kind: "random",
            shape,
            columns,
            expected: None,
        });
    }
    cases
}

fn assert_legacy_invariants(batch: &ValidatedBatch, case: &str) {
    let dims = [
        batch.batch_size(),
        batch.steps(),
        batch.obs_dim(),
        batch.action_dim(),
    ];
    assert!(
        dims[..3].iter().all(|dim| *dim > 0),
        "{case}: accepted {dims:?}"
    );
    let lengths = legacy_lengths(dims).unwrap_or_else(|| panic!("{case}: accepted {dims:?}"));
    let columns = [
        batch.observations(),
        batch.actions(),
        batch.rewards(),
        batch.continues(),
        batch.mask(),
    ];
    for ((name, column), len) in LEGACY_FIELDS.into_iter().zip(columns).zip(lengths) {
        assert_eq!(column.len(), len, "{case}: {name} length");
        assert!(
            column.iter().all(|value| value.is_finite()),
            "{case}: {name} accepted a non-finite value"
        );
    }
    for (name, column) in [("continues", batch.continues()), ("mask", batch.mask())] {
        assert!(
            column.iter().all(|value| *value == 0.0 || *value == 1.0),
            "{case}: {name} accepted a non-binary value"
        );
    }
}

#[test]
fn legacy_batch_ingress_yields_a_value_or_typed_error() {
    let mut rng = SplitMix64(SEED ^ 0x10);
    let mut tally = Tally::default();
    for (index, case) in legacy_cases(&mut rng).into_iter().enumerate() {
        let LegacyCase {
            kind,
            shape,
            columns,
            expected,
        } = case;
        let [batch, steps, obs_dim, action_dim] = shape;
        let overflows = obs_dim != 0
            && action_dim != 0
            && batch.checked_mul(steps).is_none_or(|rows| {
                rows.checked_mul(obs_dim).is_none() || rows.checked_mul(action_dim).is_none()
            });
        let result = run_case(index, kind, || {
            let [observations, actions, rewards, continues, mask] = columns;
            ValidatedBatch::try_from(TransitionBatchInput::new(
                BatchShape::new(batch, steps, obs_dim, action_dim),
                observations,
                actions,
                rewards,
                continues,
                mask,
            ))
        });
        let case = format!("case {index} ({kind}, shape {shape:?})");
        if let Ok(validated) = &result {
            assert_legacy_invariants(validated, &case);
        }
        if overflows {
            assert!(
                matches!(result, Err(DataError::DimensionOverflow { .. })),
                "{case}: expected a dimension overflow, got {:?}",
                result.as_ref().err()
            );
        }
        if let Some(expected) = expected {
            assert_eq!(result.as_ref().err(), Some(&expected), "{case}");
        }
        tally.count(result.is_ok());
    }
    tally.report("legacy_batch");
}

struct Target {
    indices: Vec<usize>,
    width: usize,
    values: Vec<f32>,
}

/// Owned parts of a [`TransitionDataInput`], which exposes no accessors to mutate.
struct TransitionCase {
    shape: [usize; 4],
    observations: Vec<f32>,
    actions: Vec<f32>,
    valid: Vec<bool>,
    schema: Option<ActionSchema>,
    targets: [Option<Target>; 3],
    convention: Option<ContinuationConvention>,
    episode: [Option<Vec<bool>>; 3],
    dt: Option<Vec<f32>>,
}

fn continuous(
    width: usize,
    lower: f32,
    upper: f32,
    unit: &str,
    preprocessing: &str,
) -> ActionSchema {
    ActionSchema::Continuous {
        lower_bounds: vec![lower; width],
        upper_bounds: vec![upper; width],
        units: vec![unit.to_owned(); width],
        preprocessing: preprocessing.to_owned(),
    }
}

fn resized(len: usize, rng: &mut SplitMix64) -> usize {
    match rng.below(4) {
        0 => 0,
        1 => len.saturating_sub(1),
        2 => len + 1,
        _ => 2 * len + 1,
    }
}

impl TransitionCase {
    /// Two right-padded samples of three steps with every optional column present.
    fn valid() -> Self {
        Self {
            shape: [2, 3, 2, 2],
            observations: vec![0.1; 12],
            actions: vec![0.0; 12],
            valid: vec![true, true, true, true, true, false],
            schema: Some(continuous(2, -1.0, 1.0, "m", "identity")),
            targets: [
                Some(Target {
                    indices: vec![0, 1, 3],
                    width: 2,
                    values: vec![0.2; 6],
                }),
                Some(Target {
                    indices: vec![0, 2],
                    width: 1,
                    values: vec![1.0, -1.0],
                }),
                Some(Target {
                    indices: vec![0, 1],
                    width: 1,
                    values: vec![1.0, 1.0],
                }),
            ],
            convention: Some(ContinuationConvention::BootstrapAtTruncation),
            episode: std::array::from_fn(|_| Some(vec![false; 6])),
            dt: Some(vec![0.1; 6]),
        }
    }

    fn into_input(self) -> TransitionDataInput {
        let [batch, steps, obs_dim, action_dim] = self.shape;
        let [successors, rewards, continuations] = self.targets.map(|target| {
            target.map(|target| PackedTargetBlock::new(target.indices, target.width, target.values))
        });
        let [terminated, truncated, reset] = self.episode;
        TransitionDataInput::new(
            BatchShape::new(batch, steps, obs_dim, action_dim),
            self.observations,
            self.actions,
            self.valid,
            self.schema,
            successors,
            rewards,
            continuations,
            self.convention,
            TransitionMetadata::new(terminated, truncated, reset, self.dt),
        )
    }

    /// Applies one random fault and names it.
    fn corrupt(&mut self, rng: &mut SplitMix64) -> &'static str {
        let rows = self.valid.len().max(1);
        match rng.below(11) {
            0 => {
                self.shape[rng.below(4)] = rng.pick(&HOSTILE_DIMS);
                "hostile_dimension"
            }
            1 => {
                // A small new shape with dense columns to match reaches the checks behind the
                // shape checks.
                self.shape[rng.below(4)] = 1 + rng.below(3);
                if let Some([obs_len, action_len, rows, ..]) = legacy_lengths(self.shape) {
                    self.observations.resize(obs_len, 0.1);
                    self.actions.resize(action_len, 0.0);
                    self.valid.resize(rows, true);
                }
                "reshaped"
            }
            2 => {
                match rng.below(5) {
                    0 => self
                        .observations
                        .resize(resized(self.observations.len(), rng), 0.1),
                    1 => self.actions.resize(resized(self.actions.len(), rng), 0.0),
                    2 => self.valid.resize(resized(self.valid.len(), rng), true),
                    3 => {
                        if let Some(dt) = &mut self.dt {
                            dt.resize(resized(dt.len(), rng), 0.1);
                        }
                    }
                    _ => {
                        if let Some(target) = &mut self.targets[rng.below(3)] {
                            target.values.resize(resized(target.values.len(), rng), 0.0);
                        }
                    }
                }
                "length"
            }
            3 => {
                let value = rng.pick(&HOSTILE_FLOATS);
                let column = match rng.below(5) {
                    0 => Some(&mut self.observations),
                    1 => Some(&mut self.actions),
                    2 => self.dt.as_mut(),
                    3 => self.targets[rng.below(3)]
                        .as_mut()
                        .map(|target| &mut target.values),
                    _ => match &mut self.schema {
                        Some(ActionSchema::Continuous {
                            lower_bounds,
                            upper_bounds,
                            ..
                        }) => Some(if rng.below(2) == 0 {
                            lower_bounds
                        } else {
                            upper_bounds
                        }),
                        _ => None,
                    },
                };
                if let Some(column) = column.filter(|column| !column.is_empty()) {
                    let index = rng.below(column.len());
                    column[index] = value;
                }
                "value"
            }
            4 => {
                let width = self.shape[3].min(4);
                self.schema = match rng.below(9) {
                    0 => None,
                    1 => Some(ActionSchema::DiscreteOneHot { cardinality: 0 }),
                    2 => Some(ActionSchema::DiscreteOneHot {
                        cardinality: self.shape[3],
                    }),
                    3 => Some(ActionSchema::DiscreteOneHot {
                        cardinality: usize::MAX,
                    }),
                    4 => Some(continuous(width, -1.0, 1.0, "m", " ")),
                    5 => Some(continuous(width, 1.0, -1.0, "m", "identity")),
                    6 => Some(continuous(width, -0.0, 0.0, "m", "identity")),
                    7 => Some(continuous(width + 1, -1.0, 1.0, "m", "identity")),
                    _ => Some(continuous(width, -1.0, 1.0, "", "identity")),
                };
                "schema"
            }
            5 => {
                if !self.valid.is_empty() {
                    let index = rng.below(self.valid.len());
                    self.valid[index] = !self.valid[index];
                }
                "valid"
            }
            6 => {
                if let Some(target) = &mut self.targets[rng.below(3)] {
                    match rng.below(5) {
                        0 => target.indices = vec![usize::MAX],
                        1 => target.indices = vec![rows],
                        2 => target.indices.reverse(),
                        3 => target
                            .indices
                            .push(target.indices.last().copied().unwrap_or(0)),
                        _ => target.indices.clear(),
                    }
                }
                "indices"
            }
            7 => {
                if let Some(target) = &mut self.targets[rng.below(3)] {
                    target.width = rng.pick(&[0, 1, 3, HALF, usize::MAX]);
                }
                "width"
            }
            8 => {
                let field = rng.below(3);
                match rng.below(3) {
                    0 => self.episode[field] = None,
                    1 => {
                        if let Some(flags) = &mut self.episode[field] {
                            flags.resize(resized(flags.len(), rng), false);
                        }
                    }
                    _ => {
                        if let Some(flags) = self.episode[field].as_mut().filter(|f| !f.is_empty())
                        {
                            let index = rng.below(flags.len());
                            flags[index] = true;
                        }
                    }
                }
                "episode"
            }
            9 => {
                self.convention = match rng.below(3) {
                    0 => None,
                    1 => Some(ContinuationConvention::EpisodeEndAtTruncation),
                    _ => Some(ContinuationConvention::BootstrapAtTruncation),
                };
                "convention"
            }
            _ => {
                if let Some(target) = self.targets[2].as_mut().filter(|t| !t.values.is_empty()) {
                    let index = rng.below(target.values.len());
                    target.values[index] = rng.pick(&HOSTILE_FLOATS);
                }
                "continuation"
            }
        }
    }
}

fn assert_transition_invariants(batch: &ValidatedTransitionBatch, limits: DataLimits, case: &str) {
    let shape = batch.shape();
    let dims = [
        shape.batch_size(),
        shape.steps(),
        shape.obs_dim(),
        shape.action_dim(),
    ];
    assert!(dims.iter().all(|dim| *dim > 0), "{case}: accepted {dims:?}");
    let [_, steps, obs_dim, action_dim] = dims;
    let [obs_len, action_len, rows, ..] =
        legacy_lengths(dims).unwrap_or_else(|| panic!("{case}: accepted {dims:?}"));
    assert_eq!(batch.observations().len(), obs_len, "{case}");
    assert_eq!(batch.actions().len(), action_len, "{case}");
    assert_eq!(batch.valid().len(), rows, "{case}");
    assert!(
        batch
            .observations()
            .iter()
            .chain(batch.actions())
            .all(|value| value.is_finite()),
        "{case}: accepted a non-finite observation or action"
    );
    assert!(
        obs_len + action_len + rows <= limits.max_elements()
            && 4 * (obs_len + action_len) <= limits.max_bytes(),
        "{case}: accepted a payload above {limits:?}"
    );
    let valid_actions = batch
        .valid()
        .iter()
        .zip(batch.actions().chunks(action_dim))
        .filter(|(valid, _)| **valid)
        .map(|(_, action)| action);
    match batch.action_schema() {
        ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            units,
            preprocessing,
        } => {
            assert!(
                lower_bounds.len() == action_dim
                    && upper_bounds.len() == action_dim
                    && units.len() == action_dim
                    && !preprocessing.trim().is_empty()
                    && units.iter().all(|unit| !unit.trim().is_empty()),
                "{case}: accepted a malformed continuous schema"
            );
            for action in valid_actions {
                for ((value, lower), upper) in action.iter().zip(lower_bounds).zip(upper_bounds) {
                    assert!(
                        lower.is_finite() && upper.is_finite() && lower <= value && value <= upper,
                        "{case}: accepted an action outside its bounds"
                    );
                }
            }
        }
        ActionSchema::DiscreteOneHot { cardinality } => {
            assert_eq!(*cardinality, action_dim, "{case}");
            for action in valid_actions {
                assert!(
                    action.iter().all(|value| *value == 0.0 || *value == 1.0)
                        && action.iter().filter(|value| **value == 1.0).count() == 1,
                    "{case}: accepted an action that is not one-hot"
                );
            }
        }
        _ => {}
    }
    assert!(
        batch
            .valid()
            .chunks(steps)
            .all(|sample| sample.windows(2).all(|pair| pair[0] || !pair[1])),
        "{case}: accepted a valid row after padding"
    );
    for (block, width) in [
        (batch.successors(), obs_dim),
        (batch.rewards(), 1),
        (batch.continuations(), 1),
    ] {
        let Some(block) = block else { continue };
        assert_eq!(block.width(), width, "{case}");
        assert_eq!(
            block.values().len(),
            block.indices().len() * width,
            "{case}"
        );
        assert!(
            block.values().iter().all(|value| value.is_finite()),
            "{case}: accepted a non-finite packed target"
        );
        assert!(
            block.indices().windows(2).all(|pair| pair[0] < pair[1])
                && block
                    .indices()
                    .iter()
                    .all(|index| *index < rows && batch.valid()[*index]),
            "{case}: accepted a packed index that is unsorted, out of range or on padding"
        );
    }
    if let Some(continuations) = batch.continuations() {
        assert!(
            batch.continuation_convention().is_some()
                && continuations
                    .values()
                    .iter()
                    .all(|value| *value == 0.0 || *value == 1.0),
            "{case}: accepted continuation targets without a convention or not binary"
        );
    }
    let metadata = batch.metadata();
    let episode = [
        metadata.terminated(),
        metadata.truncated(),
        metadata.reset_before_current(),
    ];
    assert!(
        episode.iter().all(Option::is_some) || episode.iter().all(Option::is_none),
        "{case}: accepted a partial episode group"
    );
    assert!(
        episode.iter().flatten().all(|flags| flags.len() == rows),
        "{case}: accepted episode flags of the wrong length"
    );
    if let Some(dt) = metadata.dt() {
        assert_eq!(dt.len(), rows, "{case}");
        assert!(
            dt.iter()
                .zip(batch.valid())
                .all(|(dt, valid)| !valid || (dt.is_finite() && *dt > 0.0)),
            "{case}: accepted a non-positive or non-finite dt on a valid row"
        );
    }
}

#[test]
fn transition_batch_ingress_yields_a_value_or_typed_error() {
    // Most cases run under limits the valid base case fits, so that faults, not limits, decide
    // them; `new(75, 266)` is the base case's exact element and byte footprint.
    let limits = [
        None,
        None,
        Some(DataLimits::default()),
        Some(DataLimits::new(usize::MAX, usize::MAX)),
        Some(DataLimits::new(0, 0)),
        Some(DataLimits::new(64, usize::MAX)),
        Some(DataLimits::new(usize::MAX, 256)),
        Some(DataLimits::new(75, 266)),
        Some(DataLimits::new(4096, 16384)),
    ];
    let baseline = run_case(0, "valid baseline", || {
        ValidatedTransitionBatch::try_from(TransitionCase::valid().into_input())
    });
    assert!(baseline.is_ok(), "the valid baseline gave {baseline:?}");
    let mut rng = SplitMix64(SEED ^ 0x20);
    let mut tally = Tally::default();
    for index in 0..720 {
        let mut case = TransitionCase::valid();
        let mut kinds = Vec::new();
        for _ in 0..=rng.below(3) {
            kinds.push(case.corrupt(&mut rng));
        }
        let kind = kinds.join("+");
        let shape = case.shape;
        let limit = limits[index % limits.len()];
        let result = run_case(index, &kind, || match limit {
            None => ValidatedTransitionBatch::try_from(case.into_input()),
            Some(limit) => ValidatedTransitionBatch::try_from_with_limits(case.into_input(), limit),
        });
        if let Ok(batch) = &result {
            assert_transition_invariants(
                batch,
                limit.unwrap_or_default(),
                &format!("case {index} ({kind}, shape {shape:?}, limits {limit:?})"),
            );
        }
        tally.count(result.is_ok());
    }
    tally.report("transition_batch");
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
const MAX_MANIFEST_BYTES: usize = 64 * 1024;
#[cfg(all(feature = "checkpoint", feature = "flex"))]
const MAX_HEADER_BYTES: u64 = 1024 * 1024;
/// Replaces the random revision a saved model records, so manifests are byte-stable.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
const REVISION: &str = "000000000000000000000000000054a5";
#[cfg(all(feature = "checkpoint", feature = "flex"))]
const HOLE: &str = "@hostile-input-hole@";
#[cfg(all(feature = "checkpoint", feature = "flex"))]
const MANIFEST_KINDS: [&str; 9] = [
    "byte_flip",
    "truncate",
    "insert",
    "value_swap",
    "typed_edit",
    "duplicate_key",
    "deep_nesting",
    "huge_number",
    "size_boundary",
];

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn small_config(hidden: usize) -> ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(hidden);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    ConfigInput::resolve_layers(&[layer]).expect("small config resolves")
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut text, byte| {
            use std::fmt::Write;
            let _ = write!(text, "{byte:02x}");
            text
        })
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn pin_revision(manifest: &str) -> String {
    let mut value: Value = serde_json::from_str(manifest).expect("fixture manifest is valid JSON");
    value["model_revision"] = REVISION.into();
    serde_json::to_string(&value).expect("manifest serializes")
}

/// A checkpoint whose weights and revision are the same on every run.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn pinned_checkpoint(config: &ResolvedConfig, device: &Device) -> Checkpoint {
    let checkpoint = config
        .build_model_with_init(device, Init::Keyed(NoiseKey::new(SEED)))
        .expect("fixture model builds")
        .save_checkpoint()
        .expect("fixture checkpoint saves");
    Checkpoint::from_parts(
        pin_revision(checkpoint.manifest_json()),
        checkpoint.weights().to_vec(),
    )
    .expect("pinned checkpoint parts are valid")
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn lossy(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned())
}

/// JSON pointers to every node below the root.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn pointers(value: &Value, prefix: &str, out: &mut Vec<String>) {
    let children: Vec<(String, &Value)> = match value {
        Value::Object(map) => map
            .iter()
            .map(|(key, child)| (key.replace('~', "~0").replace('/', "~1"), child))
            .collect(),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .map(|(index, child)| (index.to_string(), child))
            .collect(),
        _ => return,
    };
    for (token, child) in children {
        let pointer = format!("{prefix}/{token}");
        out.push(pointer.clone());
        pointers(child, &pointer, out);
    }
}

/// Replaces one random node of the JSON `text` by raw text built for the bytes left under the
/// manifest size limit.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn splice_node(
    rng: &mut SplitMix64,
    text: &str,
    raw: impl FnOnce(&mut SplitMix64, usize) -> String,
) -> String {
    let mut value: Value = serde_json::from_str(text).expect("fixture JSON is valid");
    let mut nodes = Vec::new();
    pointers(&value, "", &mut nodes);
    let node = &nodes[rng.below(nodes.len())];
    *value
        .pointer_mut(node)
        .expect("selected JSON pointer exists") = HOLE.into();
    let hole = format!("\"{HOLE}\"");
    let text = serde_json::to_string(&value).expect("JSON serialization succeeds");
    let room = MAX_MANIFEST_BYTES.saturating_sub(text.len() - hole.len());
    text.replacen(&hole, &raw(rng, room), 1)
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn hostile_value(rng: &mut SplitMix64) -> Value {
    match rng.below(18) {
        0 => Value::Null,
        1 => true.into(),
        2 => false.into(),
        3 => 0.into(),
        4 => (-1).into(),
        5 => json!(-0.0),
        6 => json!(0.5),
        7 => u64::MAX.into(),
        8 => i64::MIN.into(),
        9 => json!(1_u64 << 53),
        10 => json!(f64::MAX),
        11 => "".into(),
        12 => "F16".into(),
        13 => "0".repeat(64).into(),
        14 => "F".repeat(32).into(),
        15 => json!([]),
        16 => json!({}),
        _ => json!([null, {"": 0}]),
    }
}

/// A replacement of the same JSON type as `leaf`, so the document still deserializes and the
/// edit reaches the semantic checks behind the parser.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn typed_replacement(rng: &mut SplitMix64, leaf: &Value, strings: &[Value]) -> Value {
    match leaf {
        Value::Bool(flag) => (!flag).into(),
        Value::Number(number) => match (number.as_u64(), number.as_f64()) {
            (Some(n), _) => rng
                .pick(&[
                    0,
                    1,
                    n.saturating_sub(1),
                    n.saturating_add(1),
                    (1 << 53) - 1,
                    1 << 53,
                    u64::from(u32::MAX) + 1,
                ])
                .into(),
            (None, Some(x)) => {
                json!(rng.pick(&[0.0, -x, 2.0 * x, x * (1.0 + f64::EPSILON), 1e-300]))
            }
            _ => (-1).into(),
        },
        Value::String(text) => match rng.below(5) {
            0 => "".into(),
            1 => text.to_uppercase().into(),
            2 => format!("{text} ").into(),
            3 if !text.is_empty() => {
                let at = rng.below(text.chars().count());
                text.chars()
                    .enumerate()
                    .map(|(index, c)| match (index == at, c) {
                        (false, c) => c,
                        (true, '0') => '1',
                        (true, _) => '0',
                    })
                    .collect::<String>()
                    .into()
            }
            _ => strings[rng.below(strings.len())].clone(),
        },
        other => other.clone(),
    }
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn huge_number(rng: &mut SplitMix64) -> String {
    match rng.below(18) {
        0 => "1e309".into(),
        1 => "-1e309".into(),
        2 => "1e39".into(),
        3 => "18446744073709551616".into(),
        4 => "-9223372036854775809".into(),
        5 => "4294967296".into(),
        6 => "9007199254740993".into(),
        7 => "1e-400".into(),
        8 => "-0".into(),
        9 => "1.0".into(),
        10 => "0.1e1".into(),
        11 => "9".repeat(400),
        12 => format!("0.{}1", "0".repeat(400)),
        13 => "NaN".into(),
        14 => "Infinity".into(),
        15 => "01".into(),
        16 => "0x10".into(),
        _ => "-".into(),
    }
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn count_objects(value: &Value) -> usize {
    match value {
        Value::Object(map) => 1 + map.values().map(count_objects).sum::<usize>(),
        Value::Array(items) => items.iter().map(count_objects).sum(),
        _ => 0,
    }
}

/// Serializes `value` compactly, repeating one member of the `target`-th object in pre-order,
/// which a `serde_json::Value` cannot represent.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn write_duplicating(
    value: &Value,
    target: usize,
    member: usize,
    replacement: Option<&Value>,
    seen: &mut usize,
    out: &mut String,
) {
    match value {
        Value::Object(map) => {
            let this = *seen;
            *seen += 1;
            out.push('{');
            for (index, (key, child)) in map.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).expect("JSON serialization succeeds"));
                out.push(':');
                write_duplicating(child, target, member, replacement, seen, out);
            }
            if this == target && !map.is_empty() {
                let (key, child) = map
                    .iter()
                    .nth(member % map.len())
                    .expect("selected object member exists");
                out.push(',');
                out.push_str(&serde_json::to_string(key).expect("JSON serialization succeeds"));
                out.push(':');
                out.push_str(
                    &serde_json::to_string(replacement.unwrap_or(child))
                        .expect("JSON serialization succeeds"),
                );
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (index, child) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_duplicating(child, target, member, replacement, seen, out);
            }
            out.push(']');
        }
        leaf => out.push_str(&serde_json::to_string(leaf).expect("JSON serialization succeeds")),
    }
}

/// One mutation of the valid JSON document `text`.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn mutate_json(kind: &str, rng: &mut SplitMix64, text: &str) -> String {
    match kind {
        "byte_flip" => {
            let mut bytes = text.as_bytes().to_vec();
            for _ in 0..=rng.below(4) {
                let at = rng.below(bytes.len());
                bytes[at] ^= 1 << rng.below(8);
            }
            lossy(bytes)
        }
        "truncate" => lossy(text.as_bytes()[..rng.below(text.len())].to_vec()),
        "insert" => {
            let mut bytes = text.as_bytes().to_vec();
            for _ in 0..=rng.below(8) {
                let at = rng.below(bytes.len() + 1);
                bytes.insert(
                    at,
                    rng.pick(b"{}[]\":,\\-+.0123456789eEtrufalsn \t\n\x00\x7f\xc3\xff"),
                );
            }
            lossy(bytes)
        }
        "value_swap" => {
            let mut value: Value = serde_json::from_str(text).expect("fixture JSON is valid");
            let mut nodes = Vec::new();
            pointers(&value, "", &mut nodes);
            let target = &nodes[rng.below(nodes.len())];
            let replacement = if rng.below(2) == 0 {
                value
                    .pointer(&nodes[rng.below(nodes.len())])
                    .expect("selected JSON pointer exists")
                    .clone()
            } else {
                hostile_value(rng)
            };
            *value
                .pointer_mut(target)
                .expect("selected JSON pointer exists") = replacement;
            serde_json::to_string(&value).expect("JSON serialization succeeds")
        }
        "typed_edit" => {
            let mut value: Value = serde_json::from_str(text).expect("fixture JSON is valid");
            let mut nodes = Vec::new();
            pointers(&value, "", &mut nodes);
            let leaves = nodes
                .into_iter()
                .filter(|node| {
                    matches!(
                        value.pointer(node),
                        Some(Value::Bool(_) | Value::Number(_) | Value::String(_))
                    )
                })
                .collect::<Vec<_>>();
            let strings = leaves
                .iter()
                .filter_map(|leaf| value.pointer(leaf).filter(|leaf| leaf.is_string()).cloned())
                .collect::<Vec<_>>();
            let target = value
                .pointer_mut(&leaves[rng.below(leaves.len())])
                .expect("selected JSON pointer exists");
            *target = typed_replacement(rng, target, &strings);
            serde_json::to_string(&value).expect("JSON serialization succeeds")
        }
        "duplicate_key" => {
            let value: Value = serde_json::from_str(text).expect("fixture JSON is valid");
            let target = rng.below(count_objects(&value));
            let member = rng.below(64);
            let replacement = (rng.below(2) == 0).then(|| hostile_value(rng));
            let mut out = String::new();
            write_duplicating(
                &value,
                target,
                member,
                replacement.as_ref(),
                &mut 0,
                &mut out,
            );
            out
        }
        "deep_nesting" => splice_node(rng, text, |rng, room| {
            let depth = rng.pick(&[16, 127, 128, 129, 1_000, 20_000, 40_000]);
            match rng.below(3) {
                0 => {
                    let depth = depth.min(room / 2);
                    format!("{}{}", "[".repeat(depth), "]".repeat(depth))
                }
                1 => {
                    let depth = depth.min(room.saturating_sub(1) / 6);
                    format!("{}0{}", "{\"k\":".repeat(depth), "}".repeat(depth))
                }
                _ => "[".repeat(depth.min(room)),
            }
        }),
        "huge_number" => splice_node(rng, text, |rng, _| huge_number(rng)),
        "size_boundary" => {
            let target = rng.pick(&[
                MAX_MANIFEST_BYTES - 1,
                MAX_MANIFEST_BYTES,
                MAX_MANIFEST_BYTES + 1,
                MAX_MANIFEST_BYTES + 4096,
                1 << 20,
            ]);
            let padding = " ".repeat(target.saturating_sub(text.len()).max(1));
            if rng.below(2) == 0 {
                padding + text
            } else {
                text.to_owned() + &padding
            }
        }
        _ => unreachable!("unknown JSON mutation {kind}"),
    }
}

/// The first manifest field whose change `parse_inference_manifest` must reject, if any: fixed
/// metadata, the weights digest and tensor inventory (the weights are unchanged), a producer
/// version outside `ACCEPTED_INFERENCE_PRODUCERS`, and the semantic identity and dimensions while
/// the resolved configuration is unchanged.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn inference_pinned_change(original: &Value, text: &str) -> Option<&'static str> {
    let Ok(mutated) = serde_json::from_str::<Value>(text) else {
        return Some("malformed JSON");
    };
    let changed = |pointer: &str| original.pointer(pointer) != mutated.pointer(pointer);
    let fixed = [
        "/format",
        "/format_version",
        "/weights_sha256",
        "/weights",
        "/architecture/family",
        "/architecture/output_meaning",
        "/observation/dtype",
        "/observation/preprocessing",
        "/action/dtype",
        "/action/encoding",
    ];
    let dependent = [
        "/architecture/semantic_identity",
        "/observation/dim",
        "/action/dim",
    ];
    let producer = "/producer/burn_version";
    let unaccepted_producer = || {
        let accepted = mutated
            .pointer(producer)
            .and_then(Value::as_str)
            .is_some_and(|version| ACCEPTED_INFERENCE_PRODUCERS.contains(&version));
        (changed(producer) && !accepted).then_some(producer)
    };
    fixed
        .into_iter()
        .find(|pointer| changed(pointer))
        .or_else(unaccepted_producer)
        .or_else(|| {
            if changed("/architecture/resolved_config") {
                None
            } else {
                dependent.into_iter().find(|pointer| changed(pointer))
            }
        })
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn load(
    config: &ResolvedConfig,
    device: &Device,
    parsed: &Result<Checkpoint, SnapshotError>,
) -> Option<Result<(), SnapshotError>> {
    parsed
        .as_ref()
        .ok()
        .map(|checkpoint| Model::load_checkpoint(config, device, checkpoint.clone()).map(|_| ()))
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
#[test]
fn inference_manifest_mutations_yield_a_value_or_typed_error() {
    let device = Device::flex();
    let config = small_config(8);
    let checkpoint = pinned_checkpoint(&config, &device);
    let original: Value =
        serde_json::from_str(checkpoint.manifest_json()).expect("fixture JSON is valid");
    let mut rng = SplitMix64(SEED ^ 0x30);
    let mut tally = Tally::default();
    for index in 0..360 {
        let kind = MANIFEST_KINDS[index % MANIFEST_KINDS.len()];
        let manifest = mutate_json(kind, &mut rng, checkpoint.manifest_json());
        let (parsed, loaded) = run_case(index, kind, || {
            let parsed = Checkpoint::from_parts(manifest.clone(), checkpoint.weights().to_vec());
            let loaded = load(&config, &device, &parsed);
            (parsed.map(|_| ()), loaded)
        });
        if manifest.len() > MAX_MANIFEST_BYTES {
            assert!(
                matches!(
                    parsed,
                    Err(SnapshotError::Limit {
                        what: "manifest bytes"
                    })
                ),
                "case {index} ({kind}): oversized manifest not rejected by its size limit"
            );
        } else if let Some(field) = inference_pinned_change(&original, &manifest) {
            assert!(
                parsed.is_err(),
                "case {index} ({kind}): manifest with changed {field} accepted"
            );
        }
        tally.count(matches!(loaded, Some(Ok(()))));
    }
    tally.report("inference_manifest");
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
const WEIGHT_KINDS: [&str; 7] = [
    "header_bit_flip",
    "data_bit_flip",
    "truncate",
    "insert",
    "header_length",
    "header_json",
    "splice",
];

/// Hand-written `SafeTensors` header edits that keep the header parseable, so each reaches the
/// checks behind the `SafeTensors` parser.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
const HEADER_EDITS: [&str; 11] = [
    "transpose_shape",
    "rename_tensor",
    "empty_name",
    "rank_nine",
    "dimension_2_53",
    "f16_dtype",
    "unknown_dtype",
    "metadata_number",
    "metadata_string",
    "extra_empty_tensor",
    "reversed_offsets",
];

/// The `SafeTensors` header JSON and the data section of `weights`.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn split_weights(weights: &[u8]) -> (Value, &[u8]) {
    let len = usize::try_from(u64::from_le_bytes(
        weights[..8]
            .try_into()
            .expect("header slice has expected width"),
    ))
    .expect("header slice has expected width");
    (
        serde_json::from_slice(&weights[8..8 + len]).expect("fixture JSON is valid"),
        &weights[8 + len..],
    )
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn join_weights(header: &str, data: &[u8]) -> Vec<u8> {
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(header.as_bytes());
    weights.extend_from_slice(data);
    weights
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn flip_bits(rng: &mut SplitMix64, bytes: &mut [u8], range: Range<usize>) {
    for _ in 0..=rng.below(3) {
        let at = range.start + rng.below(range.len());
        bytes[at] ^= 1 << rng.below(8);
    }
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn mutate_weights(kind: &str, rng: &mut SplitMix64, weights: &[u8], other: &[u8]) -> Vec<u8> {
    let header_end = 8 + u64::from_le_bytes(
        weights[..8]
            .try_into()
            .expect("header slice has expected width"),
    ) as usize;
    let other_end = 8 + u64::from_le_bytes(
        other[..8]
            .try_into()
            .expect("header slice has expected width"),
    ) as usize;
    let mut out = weights.to_vec();
    match kind {
        "header_bit_flip" => flip_bits(rng, &mut out, 8..header_end),
        "data_bit_flip" => flip_bits(rng, &mut out, header_end..weights.len()),
        "truncate" => out.truncate(if rng.below(2) == 0 {
            rng.below(16)
        } else {
            rng.below(weights.len())
        }),
        "insert" => {
            for _ in 0..=rng.below(8) {
                let at = rng.below(out.len() + 1);
                out.insert(at, rng.next_u64() as u8);
            }
        }
        "header_length" => {
            let header = (header_end - 8) as u64;
            let available = (weights.len() - 8) as u64;
            let declared = rng.pick(&[
                0,
                1,
                2,
                header - 1,
                header + 1,
                available,
                available + 1,
                MAX_HEADER_BYTES,
                MAX_HEADER_BYTES + 1,
                100_000_001,
                u64::from(u32::MAX),
                1 << 53,
                i64::MAX as u64,
                u64::MAX,
                SEED.rotate_left(17),
            ]);
            out[..8].copy_from_slice(&declared.to_le_bytes());
        }
        "header_json" => {
            let text = std::str::from_utf8(&weights[8..header_end])
                .expect("fixture header is UTF-8")
                .trim_end();
            let edit = rng.pick(&[
                "byte_flip",
                "insert",
                "value_swap",
                "duplicate_key",
                "deep_nesting",
                "huge_number",
            ]);
            out = join_weights(&mutate_json(edit, rng, text), &weights[header_end..]);
        }
        "splice" => {
            let cut = rng.below(weights.len().min(other.len()));
            out = match rng.below(5) {
                0 => [&other[..other_end], &weights[header_end..]].concat(),
                1 => [&weights[..header_end], &other[other_end..]].concat(),
                2 => other.to_vec(),
                3 => [&weights[..cut], &other[cut..]].concat(),
                _ => [&other[..cut], &weights[cut..]].concat(),
            };
        }
        _ => unreachable!("unknown weights mutation {kind}"),
    }
    out
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn edit_header(edit: &str, weights: &[u8]) -> Vec<u8> {
    let (mut header, data) = split_weights(weights);
    let end = data.len();
    let tensors = header.as_object_mut().expect("header is an object");
    let matrix = tensors
        .iter()
        .find(|(_, tensor)| {
            tensor["shape"]
                .as_array()
                .is_some_and(|shape| shape.len() == 2 && shape[0] != shape[1])
        })
        .map(|(name, _)| name.clone())
        .expect("fixture matrix tensor exists");
    let empty = |shape: Value| json!({"dtype": "F32", "shape": shape, "data_offsets": [end, end]});
    match edit {
        "transpose_shape" => {
            let shape = tensors[&matrix]["shape"]
                .as_array_mut()
                .expect("header field is an array");
            shape.reverse();
        }
        "rename_tensor" | "empty_name" => {
            let tensor = tensors.remove(&matrix).expect("selected tensor exists");
            let name = if edit == "empty_name" {
                ""
            } else {
                "hostile.renamed"
            };
            tensors.insert(name.into(), tensor);
        }
        "rank_nine" => {
            tensors.insert(
                "hostile.rank".into(),
                empty(json!([1, 1, 1, 1, 1, 1, 1, 1, 0])),
            );
        }
        "dimension_2_53" => {
            tensors.insert("hostile.dimension".into(), empty(json!([1_u64 << 53, 0])));
        }
        "f16_dtype" => {
            let tensor = &mut tensors[&matrix];
            tensor["dtype"] = "F16".into();
            let columns = tensor["shape"][1]
                .as_u64()
                .expect("shape dimension is an integer");
            tensor["shape"][1] = (2 * columns).into();
        }
        "unknown_dtype" => tensors[&matrix]["dtype"] = "F33".into(),
        "metadata_number" => {
            tensors.insert("__metadata__".into(), json!({"key": 1}));
        }
        "metadata_string" => {
            tensors.insert("__metadata__".into(), json!({"key": "value"}));
        }
        "extra_empty_tensor" => {
            tensors.insert("hostile.empty".into(), empty(json!([0])));
        }
        "reversed_offsets" => {
            let offsets = tensors[&matrix]["data_offsets"]
                .as_array_mut()
                .expect("header field is an array");
            offsets.reverse();
        }
        _ => unreachable!("unknown header edit {edit}"),
    }
    join_weights(
        &serde_json::to_string(&header).expect("JSON serialization succeeds"),
        data,
    )
}

/// The manifest tensor inventory that matches a `SafeTensors` payload.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
fn inventory(weights: &[u8]) -> Value {
    let parsed = SafeTensors::deserialize(weights).expect("fixture weights deserialize");
    let mut specs = parsed
        .tensors()
        .into_iter()
        .map(|(name, tensor)| {
            json!({"name": name, "shape": tensor.shape(), "dtype": format!("{:?}", tensor.dtype())})
        })
        .collect::<Vec<_>>();
    specs.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    specs.into()
}

#[cfg(all(feature = "checkpoint", feature = "flex"))]
#[test]
fn inference_weights_mutations_yield_a_value_or_typed_error() {
    let device = Device::flex();
    let config = small_config(8);
    let checkpoint = pinned_checkpoint(&config, &device);
    let other = pinned_checkpoint(&small_config(16), &device);
    let original: Value =
        serde_json::from_str(checkpoint.manifest_json()).expect("fixture JSON is valid");
    let weights = checkpoint.weights();
    let mut rng = SplitMix64(SEED ^ 0x40);
    let mut blobs = (0..315)
        .map(|index| {
            let kind = WEIGHT_KINDS[index % WEIGHT_KINDS.len()];
            (
                kind,
                mutate_weights(kind, &mut rng, weights, other.weights()),
            )
        })
        .collect::<Vec<_>>();
    blobs.extend(HEADER_EDITS.map(|edit| (edit, edit_header(edit, weights))));
    let mut tally = Tally::default();
    for (blob_index, (kind, blob)) in blobs.into_iter().enumerate() {
        let index = 2 * blob_index;
        let stale = run_case(index, kind, || {
            Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), blob.clone()).map(|_| ())
        });
        tally.count(stale.is_ok());
        if blob != weights {
            let declared = blob.get(..8).map(|prefix| {
                u64::from_le_bytes(prefix.try_into().expect("header slice has expected width"))
            });
            let expected = match (declared, kind) {
                (None, _) => Some("truncated header length"),
                (Some(len), _) if len > MAX_HEADER_BYTES || len > (blob.len() - 8) as u64 => {
                    Some("header bytes")
                }
                (_, "empty_name") => Some("empty tensor name"),
                (_, "rank_nine") => Some("tensor rank"),
                (_, "dimension_2_53") => Some("tensor dimension"),
                _ => None,
            };
            let reason = match &stale {
                Err(SnapshotError::Weights { reason }) => Some(*reason),
                Err(SnapshotError::Limit { what }) => Some(*what),
                _ => None,
            };
            assert!(
                matches!(
                    stale,
                    Err(SnapshotError::Weights { .. }
                        | SnapshotError::Limit { .. }
                        | SnapshotError::SafeTensors(_)
                        | SnapshotError::Digest)
                ) && expected.is_none_or(|expected| reason == Some(expected)),
                "case {index} ({kind}): changed weights under the original digest gave {stale:?}"
            );
        }

        // Reseal the manifest so the digest, and the inventory when the payload parses, match.
        let payload_parses = matches!(stale, Ok(()) | Err(SnapshotError::Digest));
        let mut resealed = original.clone();
        resealed["weights_sha256"] = digest(&blob).into();
        if payload_parses {
            resealed["weights"] = inventory(&blob);
        }
        let inventory_changed = resealed["weights"] != original["weights"];
        let (parsed, loaded) = run_case(index + 1, kind, || {
            let parsed = Checkpoint::from_parts(
                serde_json::to_string(&resealed).expect("JSON serialization succeeds"),
                blob,
            );
            let loaded = load(&config, &device, &parsed);
            (parsed.map(|_| ()), loaded)
        });
        if kind == "f16_dtype" {
            assert!(
                matches!(
                    parsed,
                    Err(SnapshotError::Weights {
                        reason: "unsupported tensor dtype"
                    })
                ),
                "case {} ({kind}): resealed F16 tensor gave {parsed:?}",
                index + 1
            );
        }
        if inventory_changed {
            assert!(
                !matches!(loaded, Some(Ok(()))),
                "case {} ({kind}): weights whose names or shapes differ from the model loaded",
                index + 1
            );
        }
        tally.count(matches!(loaded, Some(Ok(()))));
    }
    tally.report("inference_weights");
}

/// `SafeTensors` 0.8 validates each tensor's offsets with checked arithmetic, then adds the last
/// end offset to the header length unchecked; eight byte tensors chained to `2^64 - 8` reach it
/// unless the weights check rejects offsets past the payload first.
#[cfg(all(feature = "checkpoint", feature = "flex"))]
#[test]
fn inference_weights_with_offsets_near_usize_max_yield_a_typed_error() {
    let checkpoint = pinned_checkpoint(&small_config(8), &Device::flex());
    let size = (1_u64 << 61) - 1;
    let header = (0..8_u64)
        .map(|index| {
            (
                format!("t{index}"),
                json!({"dtype": "U8", "shape": [size], "data_offsets": [index * size, (index + 1) * size]}),
            )
        })
        .collect::<Map<_, _>>();
    let blob = join_weights(&Value::Object(header).to_string(), &[]);
    let mut tally = Tally::default();
    let stale = run_case(0, "offset_chain_overflow", || {
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), blob).map(|_| ())
    });
    assert!(
        matches!(
            stale,
            Err(SnapshotError::Weights {
                reason: "tensor data offsets exceed the payload"
            })
        ),
        "offsets past the payload gave {stale:?}"
    );
    tally.count(stale.is_ok());
    tally.report("inference_weights_offset_overflow");
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
struct TrainerFixture {
    config: ResolvedConfig,
    recipe: Recipe,
    device: Device,
    inference: Checkpoint,
    trainer: TrainerCheckpoint,
}

/// Renumbers the random Burn parameter IDs of an optimizer record in module-path order, so the
/// record's bytes, and every mutation of them, are the same on every run.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn canonical_optimizer(bytes: &[u8]) -> Vec<u8> {
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(bytes.to_vec()))
        .expect("fixture Burnpack bytes parse");
    let mut by_path = reader
        .metadata()
        .iter()
        .map(|(id, path)| (path.clone(), id.clone()))
        .collect::<Vec<_>>();
    by_path.sort();
    let renumber = by_path
        .iter()
        .enumerate()
        .map(|(index, (_, id))| (id.clone(), (index + 1).to_string()))
        .collect::<BTreeMap<_, _>>();
    let rename = |key: &str| match key.split_once('.') {
        Some((id, suffix)) if renumber.contains_key(id) => format!("{}.{suffix}", renumber[id]),
        _ => key.to_owned(),
    };
    let scalars = reader.scalars().clone();
    let mut tensors = reader
        .into_tensors()
        .expect("fixture tensors decode")
        .into_iter()
        .map(|tensor| {
            let (name, dtype, shape, id, data) =
                tensor.into_parts().expect("fixture tensor splits");
            let id = id.map(|id| {
                renumber[&id.to_string()]
                    .parse::<u64>()
                    .expect("canonical parameter ID parses")
            });
            Tensor::new(rename(&name), dtype, shape, id, data)
        })
        .collect::<Vec<_>>();
    // The writer lays tensors out in list order.
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = Writer::new(tensors);
    for (path, id) in &by_path {
        writer = writer.with_metadata(&renumber[id], path);
    }
    for (key, value) in scalars {
        writer = writer.with_scalar(&rename(&key), value);
    }
    writer
        .into_bytes()
        .expect("Burnpack writer serializes")
        .to_vec()
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn reseal_optimizer(manifest: &Value, optimizer: &[u8]) -> String {
    let mut manifest = manifest.clone();
    manifest["optimizer"]["len"] = optimizer.len().into();
    manifest["optimizer"]["sha256"] = digest(optimizer).into();
    serde_json::to_string(&manifest).expect("JSON serialization succeeds")
}

/// A one-step trainer checkpoint whose inference revision and optimizer parameter IDs are
/// pinned.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn trainer_fixture(hidden: usize) -> TrainerFixture {
    let device = Device::flex().autodiff();
    let config = small_config(hidden);
    let recipe = Recipe::default();
    let mut fitter = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(SEED)),
    )
    .expect("fixture fitter initializes");
    let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![0.0, 0.5, -0.5, 1.0],
        vec![true, true],
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .expect("fixture transition batch validates");
    let noise = Noise::Keyed {
        key: NoiseKey::new(SEED),
        stream: StreamId::new(1),
    };
    drop(
        fitter
            .step(&batch, noise)
            .expect("fixture training step succeeds"),
    );
    let rng = RngSnapshot::try_new(
        NoiseKey::new(SEED),
        vec![StreamCursor::new(
            TrainerStream::Minibatch,
            StreamId::new(2),
            1,
        )],
    )
    .expect("fixture RNG snapshot validates");
    let (inference, trainer) = fitter
        .save_trainer(Some(&rng))
        .expect("trainer checkpoint saves");
    let inference_manifest = pin_revision(inference.manifest_json());
    let mut manifest: Value =
        serde_json::from_str(trainer.manifest_json()).expect("fixture JSON is valid");
    manifest["model_revision"] = REVISION.into();
    manifest["inference_manifest_sha256"] = digest(inference_manifest.as_bytes()).into();
    let optimizer = canonical_optimizer(trainer.optimizer_bytes());
    let trainer = TrainerCheckpoint::from_parts(
        reseal_optimizer(&manifest, &optimizer),
        optimizer,
        SnapshotLimits::default(),
    )
    .expect("trainer checkpoint parts are valid");
    let fixture = TrainerFixture {
        inference: Checkpoint::from_parts(inference_manifest, inference.weights().to_vec())
            .expect("inference checkpoint parts are valid"),
        trainer,
        config,
        recipe,
        device,
    };
    fixture
        .restore(&Ok(fixture.trainer.clone()))
        .expect("fixture restore succeeds")
        .expect("fixture restore returns a trainer");
    fixture
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
impl TrainerFixture {
    fn restore(
        &self,
        parsed: &Result<TrainerCheckpoint, SnapshotError>,
    ) -> Option<Result<(), SnapshotError>> {
        parsed.as_ref().ok().map(|trainer| {
            Fitter::restore(
                self.config.clone(),
                self.recipe.clone(),
                &self.device,
                self.inference.clone(),
                trainer.clone(),
                SnapshotLimits::default(),
            )
            .map(|_| ())
        })
    }
}

/// The first manifest field whose change `parse_trainer_manifest` must reject, if any: fixed
/// codec metadata, the optimizer length and digest (the bytes are unchanged), the recipe's fixed
/// optimizer settings, and the recipe identity while the rest of the recipe is unchanged.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn trainer_pinned_change(original: &Value, text: &str) -> Option<&'static str> {
    let Ok(mutated) = serde_json::from_str::<Value>(text) else {
        return Some("malformed JSON");
    };
    let changed = |pointer: &str| original.pointer(pointer) != mutated.pointer(pointer);
    let fixed = [
        "/format",
        "/format_version",
        "/optimizer/codec",
        "/optimizer/burn_version",
        "/optimizer/len",
        "/optimizer/sha256",
        "/recipe/name",
        "/recipe/version",
        "/recipe/optimizer",
    ];
    let recipe_without_identity = |manifest: &Value| {
        let mut recipe = manifest.get("recipe").cloned();
        if let Some(Value::Object(recipe)) = &mut recipe {
            recipe.remove("recipe_identity");
        }
        recipe
    };
    fixed
        .into_iter()
        .find(|pointer| changed(pointer))
        .or_else(|| {
            (recipe_without_identity(original) == recipe_without_identity(&mutated)
                && changed("/recipe/recipe_identity"))
            .then_some("/recipe/recipe_identity")
        })
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
#[test]
fn trainer_restore_rejects_an_optimizer_record_that_disagrees_with_progress() {
    let fixture = trainer_fixture(8);
    let manifest: Value =
        serde_json::from_str(fixture.trainer.manifest_json()).expect("fixture JSON is valid");
    let restore = |manifest: &Value, optimizer: Vec<u8>| {
        fixture.restore(&TrainerCheckpoint::from_parts(
            reseal_optimizer(manifest, &optimizer),
            optimizer,
            SnapshotLimits::default(),
        ))
    };
    let fresh = Fitter::new_with_init(
        fixture.config.clone(),
        fixture.recipe.clone(),
        &fixture.device,
        Init::Keyed(NoiseKey::new(SEED)),
    )
    .expect("fresh fitter builds");
    let (_, untrained) = fresh.save_trainer(None).expect("fresh trainer saves");
    let empty_record = untrained.optimizer_bytes().to_vec();

    assert!(matches!(
        restore(&manifest, empty_record),
        Some(Err(SnapshotError::MissingOptimizerState { .. }))
    ));

    let mut no_progress = manifest.clone();
    no_progress["progress"]["fit_steps"] = 0.into();
    no_progress["optimizer"]["parameter_paths"] = Value::Array(Vec::new());
    assert!(matches!(
        restore(&no_progress, fixture.trainer.optimizer_bytes().to_vec()),
        Some(Err(SnapshotError::OptimizerProgressMismatch {
            fit_steps: 0,
            ..
        }))
    ));
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
#[test]
fn trainer_manifest_mutations_yield_a_value_or_typed_error() {
    let fixture = trainer_fixture(8);
    let manifest = fixture.trainer.manifest_json();
    let optimizer = fixture.trainer.optimizer_bytes();
    let original: Value = serde_json::from_str(manifest).expect("fixture JSON is valid");
    let mut rng = SplitMix64(SEED ^ 0x50);
    let mut tally = Tally::default();
    for index in 0..360 {
        let kind = MANIFEST_KINDS[index % MANIFEST_KINDS.len()];
        let mutated = mutate_json(kind, &mut rng, manifest);
        let (parsed, restored) = run_case(index, kind, || {
            let parsed = TrainerCheckpoint::from_parts(
                mutated.clone(),
                optimizer.to_vec(),
                SnapshotLimits::default(),
            );
            let restored = fixture.restore(&parsed);
            (parsed.map(|_| ()), restored)
        });
        if mutated.len() > MAX_MANIFEST_BYTES {
            assert!(
                matches!(
                    parsed,
                    Err(SnapshotError::Limit {
                        what: "manifest bytes"
                    })
                ),
                "case {index} ({kind}): oversized manifest not rejected by its size limit"
            );
        } else if let Some(field) = trainer_pinned_change(&original, &mutated) {
            assert!(
                parsed.is_err(),
                "case {index} ({kind}): manifest with changed {field} accepted"
            );
        }
        // `Fitter::restore` binds the trainer manifest to its inference checkpoint.
        if let Ok(value) = serde_json::from_str::<Value>(&mutated)
            && ["/inference_manifest_sha256", "/model_revision"]
                .iter()
                .any(|pointer| value.pointer(pointer) != original.pointer(pointer))
        {
            assert!(
                !matches!(restored, Some(Ok(()))),
                "case {index} ({kind}): trainer manifest bound to another inference checkpoint restored"
            );
        }
        tally.count(matches!(restored, Some(Ok(()))));
    }
    tally.report("trainer_manifest");
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
const OPTIMIZER_KINDS: [&str; 6] = [
    "header_bit_flip",
    "data_bit_flip",
    "truncate",
    "insert",
    "metadata_size",
    "splice",
];

/// End of a Burnpack record's header and metadata: its 256-byte aligned data section start.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn burnpack_data_start(bytes: &[u8]) -> usize {
    let metadata = u32::from_le_bytes(
        bytes[6..10]
            .try_into()
            .expect("header slice has expected width"),
    ) as usize;
    (10 + metadata).div_ceil(256) * 256
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn mutate_optimizer(kind: &str, rng: &mut SplitMix64, bytes: &[u8], other: &[u8]) -> Vec<u8> {
    let data_start = burnpack_data_start(bytes).min(bytes.len());
    let other_start = burnpack_data_start(other).min(other.len());
    let mut out = bytes.to_vec();
    match kind {
        "header_bit_flip" => flip_bits(rng, &mut out, 0..data_start),
        "data_bit_flip" => flip_bits(rng, &mut out, data_start..bytes.len()),
        "truncate" => out.truncate(if rng.below(2) == 0 {
            rng.below(32)
        } else {
            rng.below(bytes.len())
        }),
        "insert" => {
            for _ in 0..=rng.below(8) {
                let at = rng.below(out.len() + 1);
                out.insert(at, rng.next_u64() as u8);
            }
        }
        "metadata_size" => {
            let metadata = u32::from_le_bytes(
                bytes[6..10]
                    .try_into()
                    .expect("header slice has expected width"),
            );
            let available =
                u32::try_from(bytes.len() - 10).expect("Burnpack payload length fits u32");
            let declared = rng.pick(&[
                0,
                1,
                metadata - 1,
                metadata + 1,
                available,
                available + 1,
                100 * 1024 * 1024,
                100 * 1024 * 1024 + 1,
                u32::MAX,
                SEED as u32,
            ]);
            out[6..10].copy_from_slice(&declared.to_le_bytes());
        }
        "splice" => {
            let cut = rng.below(bytes.len().min(other.len()));
            out = match rng.below(5) {
                0 => [&other[..other_start], &bytes[data_start..]].concat(),
                1 => [&bytes[..data_start], &other[other_start..]].concat(),
                2 => other.to_vec(),
                3 => [&bytes[..cut], &other[cut..]].concat(),
                _ => [&other[..cut], &bytes[cut..]].concat(),
            };
        }
        _ => unreachable!("unknown optimizer mutation {kind}"),
    }
    out
}

#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
#[test]
fn trainer_optimizer_mutations_yield_a_value_or_typed_error() {
    let fixture = trainer_fixture(8);
    let other = trainer_fixture(16);
    let manifest = fixture.trainer.manifest_json();
    let optimizer = fixture.trainer.optimizer_bytes();
    let original: Value = serde_json::from_str(manifest).expect("fixture JSON is valid");
    let mut rng = SplitMix64(SEED ^ 0x60);
    let mut tally = Tally::default();
    for blob_index in 0..240 {
        let kind = OPTIMIZER_KINDS[blob_index % OPTIMIZER_KINDS.len()];
        let blob = mutate_optimizer(kind, &mut rng, optimizer, other.trainer.optimizer_bytes());
        let index = 2 * blob_index;
        let stale = run_case(index, kind, || {
            TrainerCheckpoint::from_parts(
                manifest.to_owned(),
                blob.clone(),
                SnapshotLimits::default(),
            )
            .map(|_| ())
        });
        assert!(
            blob == optimizer || matches!(stale, Err(SnapshotError::Digest)),
            "case {index} ({kind}): changed optimizer bytes under the original digest gave {stale:?}"
        );
        tally.count(stale.is_ok());

        // Reseal the manifest so the bytes reach the optimizer record codec in `Fitter::restore`.
        let resealed = reseal_optimizer(&original, &blob);
        let restored = run_case(index + 1, kind, || {
            let parsed = TrainerCheckpoint::from_parts(resealed, blob, SnapshotLimits::default());
            fixture.restore(&parsed)
        });
        tally.count(matches!(restored, Some(Ok(()))));
    }
    tally.report("trainer_optimizer");
}

/// `optimizer` with the scalar `key` replaced by `value`.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
fn replace_scalar(optimizer: &[u8], key: &str, value: Scalar) -> Vec<u8> {
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(optimizer.to_vec()))
        .expect("optimizer Burnpack bytes parse");
    let metadata = reader.metadata().clone();
    let mut scalars = reader.scalars().clone();
    assert!(
        scalars.insert(key.to_owned(), value).is_some(),
        "no scalar {key}"
    );
    let mut writer = Writer::new(reader.into_tensors().expect("fixture tensors decode"));
    for (id, path) in &metadata {
        writer = writer.with_metadata(id, path);
    }
    for (key, value) in scalars {
        writer = writer.with_scalar(&key, value);
    }
    writer
        .into_bytes()
        .expect("Burnpack writer serializes")
        .to_vec()
}

/// Burn rebuilds each parameter's Adam state at the rank its `{id}.__rank` scalar declares and
/// panics when that disagrees with the moments, so `Fitter::restore` checks the scalar too.
#[cfg(all(feature = "flex", feature = "training", feature = "checkpoint"))]
#[test]
fn trainer_optimizer_with_inconsistent_rank_scalar_yields_a_typed_error() {
    use burn_pack::Scalar;
    let fixture = trainer_fixture(8);
    let original: Value =
        serde_json::from_str(fixture.trainer.manifest_json()).expect("fixture JSON is valid");
    let mut tally = Tally::default();
    let own = Reader::from_bytes(Bytes::from_bytes_vec(
        fixture.trainer.optimizer_bytes().to_vec(),
    ))
    .expect("fixture optimizer bytes parse")
    .scalars()["1.__rank"];
    // Every rank a record could name except the parameter's own; rank 9 and above also reaches
    // Burn's unsupported-rank panic.
    let ranks = [
        Scalar::Int(-1),
        Scalar::Float(1.0),
        Scalar::Float(2.0),
        Scalar::Bool(true),
        Scalar::UInt(0),
        Scalar::UInt(1),
        Scalar::UInt(2),
        Scalar::UInt(3),
        Scalar::UInt(9),
        Scalar::UInt(u64::MAX),
    ]
    .into_iter()
    .filter(|rank| *rank != own)
    .collect::<Vec<_>>();
    assert_eq!(
        ranks.len(),
        9,
        "the record's own rank {own:?} is not one of the listed ranks"
    );
    for (index, rank) in ranks.iter().copied().enumerate() {
        let optimizer = replace_scalar(fixture.trainer.optimizer_bytes(), "1.__rank", rank);
        let manifest = reseal_optimizer(&original, &optimizer);
        let restored = run_case(index, &format!("rank {rank:?}"), || {
            let parsed =
                TrainerCheckpoint::from_parts(manifest, optimizer, SnapshotLimits::default());
            fixture.restore(&parsed)
        });
        assert!(
            matches!(restored, Some(Err(SnapshotError::Optimizer { .. }))),
            "rank scalar {rank:?} gave {restored:?}"
        );
        tally.count(matches!(restored, Some(Ok(()))));
    }
    // The record's own rank, written back as the same scalar, still restores.
    let optimizer = replace_scalar(fixture.trainer.optimizer_bytes(), "1.__rank", own);
    let manifest = reseal_optimizer(&original, &optimizer);
    let restored = run_case(ranks.len(), &format!("own rank {own:?}"), || {
        let parsed = TrainerCheckpoint::from_parts(manifest, optimizer, SnapshotLimits::default());
        fixture.restore(&parsed)
    });
    assert!(
        matches!(restored, Some(Ok(()))),
        "the record's own rank gave {restored:?}"
    );
    tally.count(true);
    tally.report("trainer_optimizer_rank_scalar");
}

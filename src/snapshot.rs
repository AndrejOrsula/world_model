//! Stable snapshot descriptors, payload containers, limits, and RNG cursor domains.
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::NoiseKey;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::StreamId;

/// Burn version recorded in snapshot provenance.
///
/// Dynamics model inference accepts this and [`ACCEPTED_INFERENCE_PRODUCERS`].
pub const BURN_VERSION: &str = "0.22.1";

/// Exact Burn versions accepted as dynamics model inference producers.
///
/// Matching uses exact strings. The list includes [`BURN_VERSION`]. Each older version has a
/// committed fixture whose single-thread Flex output matches its recorded goldens. Optimizer
/// records have no cross-version guarantee.
pub const ACCEPTED_INFERENCE_PRODUCERS: &[&str] = &["0.22.0", BURN_VERSION];

const DEFAULT_MAX_WEIGHTS_BYTES: usize = 1024 * 1024 * 1024;
const DEFAULT_MAX_OPTIMIZER_BYTES: usize = 3 * 1024 * 1024 * 1024;

/// Model family named by snapshot descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SnapshotFamily {
    Dynamics,
}

/// Payload role named by snapshot descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SnapshotKind {
    Inference,
    Trainer,
}

/// Snapshot family, payload kind, and format version, available without codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SnapshotDescriptor {
    family: SnapshotFamily,
    kind: SnapshotKind,
    version: u32,
}

impl SnapshotDescriptor {
    /// Version 1 inference snapshot descriptor for the dynamics model family.
    pub const DYNAMICS_INFERENCE_V1: Self = Self {
        family: SnapshotFamily::Dynamics,
        kind: SnapshotKind::Inference,
        version: 1,
    };

    /// Version 1 trainer snapshot descriptor for the dynamics model family.
    pub const DYNAMICS_TRAINER_V1: Self = Self {
        family: SnapshotFamily::Dynamics,
        kind: SnapshotKind::Trainer,
        version: 1,
    };

    /// Model family identified by this descriptor.
    pub const fn family(self) -> SnapshotFamily {
        self.family
    }

    /// Payload role identified by this descriptor.
    pub const fn kind(self) -> SnapshotKind {
        self.kind
    }

    /// Snapshot format version identified by this descriptor.
    pub const fn version(self) -> u32 {
        self.version
    }

    /// Stable format name associated with this payload kind.
    ///
    /// Returns `world_model.inference` for inference snapshots and `world_model.trainer` for
    /// trainer snapshots. The family and version are separate descriptor fields.
    pub const fn format_name(self) -> &'static str {
        match self.kind {
            SnapshotKind::Inference => "world_model.inference",
            SnapshotKind::Trainer => "world_model.trainer",
        }
    }
}

#[cfg(feature = "checkpoint")]
/// Validated dynamics model inference manifest and weights payload.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub(crate) manifest: String,
    pub(crate) weights: Vec<u8>,
}

#[derive(Clone, Debug)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
/// Validated trainer manifest and optimizer payload.
pub struct TrainerCheckpoint {
    pub(crate) manifest: String,
    pub(crate) optimizer: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
/// Caller-configurable snapshot payload limits in bytes. Defaults are 1 GiB for weights and 3 GiB
/// for optimizer data.
///
/// `max_weights_bytes` caps serialized inference weights. `max_optimizer_bytes` caps trainer data.
/// Weights are F32. Each tensor has rank ≤8 and ≤256 Mi elements, with at most 100,000 tensors.
/// The weights byte limit also bounds aggregate elements. Trainer restore rewrites optimizer
/// parameter IDs while keeping the original record, so optimizer payload memory can reach twice
/// `max_optimizer_bytes`. Model allocation and load overhead can use additional memory.
pub struct SnapshotLimits {
    /// Maximum inference weights payload size, in bytes.
    pub max_weights_bytes: usize,
    /// Maximum trainer optimizer payload size, in bytes.
    pub max_optimizer_bytes: usize,
}

impl Default for SnapshotLimits {
    /// Returns limits of 1 GiB for inference weights and 3 GiB for trainer optimizer data.
    fn default() -> Self {
        Self {
            max_weights_bytes: DEFAULT_MAX_WEIGHTS_BYTES,
            max_optimizer_bytes: DEFAULT_MAX_OPTIMIZER_BYTES,
        }
    }
}

impl SnapshotLimits {
    /// Sets the maximum inference weights payload size, in bytes.
    #[must_use]
    pub const fn with_max_weights_bytes(mut self, max_weights_bytes: usize) -> Self {
        self.max_weights_bytes = max_weights_bytes;
        self
    }

    /// Sets the maximum trainer optimizer payload size, in bytes.
    #[must_use]
    pub const fn with_max_optimizer_bytes(mut self, max_optimizer_bytes: usize) -> Self {
        self.max_optimizer_bytes = max_optimizer_bytes;
        self
    }
}

/// Key and stream cursors restored from a trainer checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub struct RngSnapshot {
    pub(crate) key: NoiseKey,
    pub(crate) streams: Vec<StreamCursor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
/// Position of a keyed random stream. The `stream` and `id` fields select the substream.
/// `next_counter` gives its next draw counter.
pub struct StreamCursor {
    pub(crate) stream: TrainerStream,
    pub(crate) id: StreamId,
    pub(crate) next_counter: u64,
}

/// Consumption-ordered random streams persisted by trainer checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub enum TrainerStream {
    Minibatch,
}

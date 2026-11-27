//! Stable snapshot descriptors, payloads, limits, and RNG cursor domains.
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::NoiseKey;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::StreamId;

/// Burn version recorded in snapshot provenance.
///
/// Trainer v1 requires this exact version. Inference accepts [`ACCEPTED_INFERENCE_PRODUCERS`].
pub const BURN_VERSION: &str = "0.22.1";

/// Burn versions accepted as inference producers, matched by exact string.
///
/// Each older version has a fixture matching recorded single-thread Flex outputs.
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
    pub const DYNAMICS_INFERENCE_V1: Self = Self {
        family: SnapshotFamily::Dynamics,
        kind: SnapshotKind::Inference,
        version: 1,
    };

    pub const DYNAMICS_TRAINER_V1: Self = Self {
        family: SnapshotFamily::Dynamics,
        kind: SnapshotKind::Trainer,
        version: 1,
    };

    pub const fn family(self) -> SnapshotFamily {
        self.family
    }

    pub const fn kind(self) -> SnapshotKind {
        self.kind
    }

    pub const fn version(self) -> u32 {
        self.version
    }

    /// Stable format name, either `world_model.inference` or `world_model.trainer`.
    /// Family and version are separate fields.
    pub const fn format_name(self) -> &'static str {
        match self.kind {
            SnapshotKind::Inference => "world_model.inference",
            SnapshotKind::Trainer => "world_model.trainer",
        }
    }
}

#[cfg(feature = "checkpoint")]
/// Validated inference checkpoint with a JSON manifest and `SafeTensors` weights.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub(crate) manifest: String,
    pub(crate) weights: Vec<u8>,
}

#[derive(Clone, Debug)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
/// Trainer manifest and `BurnPack` optimizer payload. Ingestion checks the manifest, payload size
/// and SHA-256 digest. Restore checks the record against model parameters. The producer supplies
/// the update count. Verify producer identity separately.
pub struct TrainerCheckpoint {
    pub(crate) manifest: String,
    pub(crate) optimizer: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
/// Defaults to 1 GiB of inference weights and 3 GiB of optimizer data. Weights can contain up
/// to 100,000 F32 tensors, each with rank ≤8 and ≤256 Mi elements. The byte limit also
/// bounds their combined size. Trainer restore can use twice `max_optimizer_bytes` while it
/// rewrites parameter IDs, plus model allocation and load overhead.
pub struct SnapshotLimits {
    /// Maximum inference weights payload size, in bytes.
    pub max_weights_bytes: usize,
    /// Maximum trainer optimizer payload size, in bytes.
    pub max_optimizer_bytes: usize,
}

impl Default for SnapshotLimits {
    fn default() -> Self {
        Self {
            max_weights_bytes: DEFAULT_MAX_WEIGHTS_BYTES,
            max_optimizer_bytes: DEFAULT_MAX_OPTIMIZER_BYTES,
        }
    }
}

impl SnapshotLimits {
    #[must_use]
    pub const fn with_max_weights_bytes(mut self, max_weights_bytes: usize) -> Self {
        self.max_weights_bytes = max_weights_bytes;
        self
    }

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
/// `stream` and `id` select the substream. `next_counter` identifies its next draw.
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

//! Stable snapshot descriptors, payload containers, limits, and RNG cursor domains.
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::NoiseKey;
#[cfg(all(feature = "training", feature = "checkpoint"))]
use crate::internal::random::StreamId;

/// Burn release this crate links, recorded as producer provenance in every snapshot.
///
/// Inference manifests record it as `producer.burn_version` and trainer manifests as
/// `optimizer.burn_version`. The version 1 trainer parser accepts no other value; the dynamics
/// model inference parser accepts the versions in [`ACCEPTED_INFERENCE_PRODUCERS`], which always
/// include this one.
pub const BURN_VERSION: &str = "0.22.1";

/// Burn releases whose dynamics model inference snapshots this build accepts as
/// `producer.burn_version`.
///
/// An explicit list, never a range, compared by exact string equality: it always contains
/// [`BURN_VERSION`], and each older release in it was admitted with the cross-version evidence that
/// the repository's supported-producer policy requires: a committed inference fixture written by
/// that release whose single-threaded Flex outputs are bit-identical under this build. Trainer
/// snapshots are not covered: their `burnpack` optimizer record has no cross-version guarantee, so
/// `optimizer.burn_version` must equal [`BURN_VERSION`]. CI checks that the list names
/// [`BURN_VERSION`] once and is unique and sorted ascending by version.
///
/// `0.22.0` was admitted with the Burn 0.22.1 upgrade: the repository's `burn-0.22.0` inference
/// fixture loads under this build with outputs bit-identical to its recorded `x86_64-fma` and
/// `aarch64-neon` goldens.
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

/// Stable format identity available even when serialization codecs are disabled.
///
/// A descriptor identifies a model family, payload kind, and format version. The fields are
/// private so callers can use the supported constants without constructing unsupported
/// combinations.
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
/// Validated inference snapshot manifest and weights payload.
///
/// The manifest is JSON and the weights are the opaque serialized model payload. Public
/// ingestion validates the manifest, payload metadata, digest, and configured byte limit before
/// constructing this container.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub(crate) manifest: String,
    pub(crate) weights: Vec<u8>,
}

#[derive(Clone, Debug)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
/// Validated trainer snapshot manifest and optimizer payload.
///
/// The manifest is JSON and the optimizer bytes contain the serialized trainer state. Public
/// ingestion validates the manifest, payload length and digest, and configured byte limit before
/// constructing this container.
pub struct TrainerCheckpoint {
    pub(crate) manifest: String,
    pub(crate) optimizer: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
/// Maximum payload sizes accepted when loading snapshots.
///
/// Both values are byte counts: `max_weights_bytes` applies to inference weights and
/// `max_optimizer_bytes` applies to trainer optimizer data. Defaults are 1 GiB and 3 GiB,
/// respectively. These limits do not change snapshot contents or serialized formats.
///
/// The weights byte limit is also the only bound on the total element count. Each tensor is
/// capped on its own (rank 8, 256 Mi elements, at most 100,000 tensors), and every tensor's data
/// must lie inside the payload as F32, so the default 1 GiB admits at most 256 Mi elements in
/// total. Raising `max_weights_bytes` raises the total, and the memory a load needs, in proportion.
///
/// Restoring a trainer checkpoint rebinds its optimizer record to the new model's parameters by
/// writing a rewritten copy beside the original, so peak memory includes two copies of the
/// optimizer payload, up to twice `max_optimizer_bytes`. Lower that limit on memory-constrained
/// hosts.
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

/// Keyed trainer random state returned by a checkpoint restore.
///
/// The serialized representation is validated against the supported algorithm and versions.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub struct RngSnapshot {
    pub(crate) key: NoiseKey,
    pub(crate) streams: Vec<StreamCursor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
/// Position of one keyed random stream in a trainer checkpoint.
///
/// The stream and stream ID select the random substream; `next_counter` records the counter to
/// use for its next draw when training resumes.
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

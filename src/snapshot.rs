//! Stable snapshot descriptors, payload containers, limits, and RNG cursor domains.

/// Burn release this crate links, recorded as producer provenance in every snapshot.
///
/// Inference manifests record it as `producer.burn_version` and trainer manifests as
/// `optimizer.burn_version`; the version 1 parsers accept no other value. Older producers are
/// accepted only when a committed fixture reproduces their recorded single-threaded Flex outputs.
pub const BURN_VERSION: &str = "0.22.0";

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

    pub const fn format_name(self) -> &'static str {
        match self.kind {
            SnapshotKind::Inference => "world_model.inference",
            SnapshotKind::Trainer => "world_model.trainer",
        }
    }
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub(crate) manifest: String,
    pub(crate) weights: Vec<u8>,
}

#[derive(Clone, Debug)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub struct TrainerCheckpoint {
    pub(crate) manifest: String,
    pub(crate) optimizer: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SnapshotLimits {
    pub max_weights_bytes: usize,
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

/// Keyed trainer random state returned by a checkpoint restore.
///
/// The serialized representation is validated against the supported algorithm and versions.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub struct RngSnapshot {
    pub(crate) key: crate::internal::random::NoiseKey,
    pub(crate) streams: Vec<StreamCursor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub struct StreamCursor {
    pub(crate) stream: TrainerStream,
    pub(crate) id: crate::internal::random::StreamId,
    pub(crate) next_counter: u64,
}

/// Consumption-ordered random streams persisted by trainer checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg(all(feature = "training", feature = "checkpoint"))]
pub enum TrainerStream {
    Minibatch,
}

//! Serialization of Burn's process-global Flex RNG for the unit tests (test support).
//!
//! Flex has one process-global random stream. `Device::seed` resets it, and `Tensor::random`
//! advances it. Tests depending on compatibility initialization or `Noise::Compat` draws must hold
//! [`FlexRngGuard`] across the full draw sequence. Every other test using that stream must also
//! hold it to prevent interleaving. Keyed initialization and noise leave this stream untouched.
//! Integration test binaries have separate streams and guards (`tests/common/mod.rs`).

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Exclusive use of the Flex RNG by one test for as long as the value lives.
#[must_use = "the Flex RNG is serialized only while the guard is held"]
pub(crate) struct FlexRngGuard {
    _lock: MutexGuard<'static, ()>,
}

impl FlexRngGuard {
    /// Blocks until no other unit test holds the guard.
    ///
    /// A test that panics while holding it poisons the mutex; the stream is then in no
    /// particular state, which the next holder reseeds or does not depend on, so the poison is
    /// ignored rather than failing every later test.
    pub(crate) fn lock() -> Self {
        static FLEX_RNG: Mutex<()> = Mutex::new(());
        Self {
            _lock: FLEX_RNG.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

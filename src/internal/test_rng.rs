//! Serialization of Burn's process-global Flex RNG for the unit tests (test support).
//!
//! Flex keeps one random stream per process. `Device::seed` replaces it, and every
//! `Tensor::random` draw advances it: compatibility initialization (`Init::Compat`,
//! `build_model`, `build_predictor`, `Fitter::new`, `Dynamics::new`, the `try_new_compat`
//! constructors, and the model build inside `Model::load_checkpoint` and `Fitter::restore`) and
//! `Noise::Compat` in `observe`, `forecast_sampled` and the transition losses. A unit test whose
//! assertion depends on those draws holds [`FlexRngGuard`] from its reseed to its last dependent
//! draw, and so does every other unit test that still draws from the stream, so that a run with
//! `--test-threads` above one cannot interleave them. A test that does not exercise compatibility
//! behaviour uses keyed initialization and keyed noise instead, which never touch the stream.
//! Integration test binaries are separate processes with their own stream and their own guard
//! (`tests/common/mod.rs`).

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

//! Helpers shared by the integration test targets that declare `mod common;`.
//!
//! Each target compiles its own copy and uses only some helpers, so every helper allows
//! `dead_code`.

use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;

use burn::tensor::Tensor;

/// Runs `future` to completion on the current thread, parking it while the future is pending.
#[allow(
    dead_code,
    reason = "Not every test target that declares `mod common;` polls futures"
)]
pub fn block_on<F: Future>(future: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread;

    struct ThreadWaker(thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

/// The bit patterns of an `f32` tensor's values in row-major order, for exact comparisons.
///
/// # Panics
///
/// When the tensor's data does not convert to `f32`.
#[allow(
    dead_code,
    reason = "Not every test target that declares `mod common;` compares bits"
)]
pub fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data should convert to f32")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Exclusive use of Burn's process-global Flex RNG by one test of this binary while it lives.
///
/// Flex keeps one random stream per process. `Device::seed` replaces it, and every
/// `Tensor::random` draw advances it: compatibility initialization (`Init::Compat`,
/// `build_model`, `build_predictor`, `Fitter::new`, the unstable `Dynamics::new` and
/// `try_new_compat` constructors, and the model build inside `Model::load_checkpoint` and
/// `Fitter::restore`) and `Noise::Compat` in `observe`, `forecast_sampled` and the transition
/// losses. A test whose assertion depends on those draws holds the guard from its reseed to its
/// last dependent draw, and every other test of the same binary that still draws from the stream
/// holds it while drawing, so `--test-threads` above one cannot interleave them. Tests that do
/// not exercise compatibility behaviour use keyed initialization and keyed noise instead, which
/// never touch the stream. A binary none of whose assertions depends on the stream needs no
/// guard.
#[allow(
    dead_code,
    reason = "Only the test targets that use Flex's global RNG take the guard"
)]
#[derive(Debug)]
#[must_use = "the Flex RNG is serialized only while the guard is held"]
pub struct FlexRngGuard {
    _lock: MutexGuard<'static, ()>,
}

#[allow(
    dead_code,
    reason = "Only the test targets that use Flex's global RNG take the guard"
)]
impl FlexRngGuard {
    /// Blocks until no other test of this binary holds the guard.
    ///
    /// A test that panics while holding it poisons the mutex; the stream is then in no
    /// particular state, which the next holder reseeds or does not depend on, so the poison is
    /// ignored rather than failing every later test.
    pub fn lock() -> Self {
        static FLEX_RNG: Mutex<()> = Mutex::new(());
        Self {
            _lock: FLEX_RNG.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

//! Each integration test binary compiles its own copy and uses a subset of these helpers.

use std::sync::{Mutex, MutexGuard, PoisonError};

use burn::tensor::Tensor;
use world_model::config::Field;
use world_model::dynamics::{
    ConfigInput as DynamicsConfigInput, ResolvedConfig as DynamicsResolvedConfig,
};

#[allow(dead_code, reason = "Used by checkpoint and trainer tests")]
pub fn action_free_dynamics_config() -> DynamicsResolvedConfig {
    let mut layer = DynamicsConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.obs_dim = Field::Set(4);
    layer.n_actions = Field::Set(0);
    DynamicsConfigInput::resolve_layers(&[layer]).expect("action-free config should resolve")
}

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

/// Flex shares one RNG across a process. If a test depends on a seeded draw, hold this guard
/// from the reseed through the last draw. Other tests in the same binary must hold it while
/// drawing, including during compatibility initialization, sampling and checkpoint restore.
/// Keyed initialization and keyed noise use independent streams.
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
    /// Wait for exclusive access. After a panic, the next test can acquire the lock and reseed.
    pub fn lock() -> Self {
        static FLEX_RNG: Mutex<()> = Mutex::new(());
        Self {
            _lock: FLEX_RNG.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

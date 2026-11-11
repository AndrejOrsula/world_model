//! Rust/WASM model boundary and reproducible synthetic gantry-robot engine.

pub mod engine;
mod simulator;
pub mod training_data;

/// Version of the JSON protocol shared by the browser worker and model.
pub const PROTOCOL_SCHEMA: u32 = 2;

pub use engine::{ForecastRequest, ForecastResponse, Lab, LabDescription};
pub use simulator::{AXES, Axis, AxisState, step as simulator_step};
pub use training_data::{generate_batch, training_config};

#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::park(),
        }
    }
}

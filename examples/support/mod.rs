pub mod fixture;

#[cfg(feature = "checkpoint")]
#[allow(
    dead_code,
    reason = "Each example uses a different subset of the shared helpers"
)]
pub mod common;

#[cfg(feature = "training")]
pub mod training_data;

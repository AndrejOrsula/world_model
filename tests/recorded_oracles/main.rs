//! Integration tests compare recorded dynamics model and inference outputs through the
//! public APIs. Tests and reference fixtures live outside the packaged crate.
//!

#![cfg(feature = "flex")]

#[path = "../common/mod.rs"]
mod common;
#[path = "../../src/internal/golden.rs"]
mod golden;

// `cfg(test)` is always set in a test target; it marks the moved reference modules as test code for
// Clippy (`allow-unwrap-in-tests`), as they were inside the library.
#[cfg(test)]
#[cfg(feature = "checkpoint")]
mod inference_fixture;
#[cfg(test)]
mod refactor_oracle;

//! Recorded reference outputs and fixtures, kept out of the crate archive.
//!
//! The dynamics model refactor reference and the Burn 0.22.0 inference fixture pin exact Flex
//! outputs through the public API. CI runs them in every Flex lane; the packaged crate ships
//! neither these tests nor their recorded values.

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

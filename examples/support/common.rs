//! Shared hashing, bounded-read, and model-configuration helpers for the examples.

use std::error::Error;
use std::future::Future;
use std::io::{self, Read};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::thread::Thread;

use sha2::Sha256;
use world_model::config::Field;
use world_model::data::ActionSchema;
use world_model::dynamics::{ConfigInput, ResolvedConfig};

/// Lowercase hexadecimal encoding used for recorded SHA-256 digests.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;

    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

/// Lowercase hexadecimal SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;

    hex(&Sha256::digest(bytes))
}

/// Read at most `limit` bytes. Return `None` if an extra byte exists, allowing callers to reject
/// oversized input before hashing or parsing.
pub fn read_at_most(reader: impl Read, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    reader
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= limit).then_some(bytes))
}

/// Drive `future` to completion on the current thread, parking between polls.
pub fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWake(Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let thread = thread::current();
    let waker = Waker::from(Arc::new(ThreadWake(thread.clone())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

/// The one-observation, one-action dynamics model the controlled-position and Cascaded Tanks
/// examples fit. Each example passes its own widths and action schema.
pub fn scalar_dynamics_config(
    hidden: usize,
    groups: usize,
    classes: usize,
    feature: usize,
    action_schema: ActionSchema,
) -> Result<ResolvedConfig, Box<dyn Error>> {
    let mut layer = ConfigInput::new(1, 1);
    layer.hidden = Field::Set(hidden);
    layer.groups = Field::Set(groups);
    layer.classes = Field::Set(classes);
    layer.feature = Field::Set(feature);
    layer.action_schema = Field::Set(action_schema);
    Ok(ConfigInput::resolve_layers(&[layer])?)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{ActionSchema, block_on, hex, read_at_most, scalar_dynamics_config, sha256_hex};

    #[test]
    fn hex_is_lowercase_and_two_digits_per_byte() {
        assert_eq!(hex(&[]), "");
        assert_eq!(hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
    }

    #[test]
    fn sha256_hex_matches_a_reference_digest() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn read_at_most_accepts_the_limit_and_stops_one_byte_past_it() {
        assert_eq!(read_at_most(&b""[..], 0).unwrap(), Some(Vec::new()));
        assert_eq!(
            read_at_most(&b"four"[..], 4).unwrap(),
            Some(b"four".to_vec())
        );
        let mut longer = Cursor::new(vec![7_u8; 1024]);
        assert_eq!(read_at_most(&mut longer, 4).unwrap(), None);
        assert_eq!(longer.position(), 5);
    }

    #[test]
    fn block_on_returns_the_ready_output() {
        assert_eq!(block_on(async { 7 }), 7);
    }

    #[test]
    fn scalar_dynamics_config_sets_every_width_and_the_schema() {
        let schema = ActionSchema::Continuous {
            lower_bounds: vec![-1.0],
            upper_bounds: vec![1.0],
            units: vec!["unitless".to_owned()],
            preprocessing: "identity".to_owned(),
        };
        let config = scalar_dynamics_config(128, 8, 4, 96, schema.clone()).unwrap();
        assert_eq!(
            (
                config.obs_dim(),
                config.action_dim(),
                config.hidden(),
                config.latent_dim(),
                config.feature_dim()
            ),
            (1, 1, 128, 32, 96)
        );
        assert_eq!(config.action_schema(), &schema);
    }
}

//! Deterministic counter-based randomness shared by model families.

/// Caller-assigned key for independent random streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NoiseKey {
    seed: u64,
}

impl NoiseKey {
    /// Create a reproducible key from a seed.
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// Return the seed value.
    pub const fn seed(self) -> u64 {
        self.seed
    }

    pub(crate) fn uniform(
        self,
        stream: StreamId,
        step: u64,
        lane: u64,
        purpose: NoisePurpose,
    ) -> f32 {
        let stream = stream.0;
        let seed = [self.seed as u32, (self.seed >> 32) as u32];
        let stream_words = philox4x32(
            [
                stream as u32,
                (stream >> 32) as u32,
                0x5354_524d,
                purpose as u32,
            ],
            seed,
        );
        let words = philox4x32(
            [
                step as u32,
                (step >> 32) as u32,
                lane as u32,
                (lane >> 32) as u32,
            ],
            [stream_words[0], stream_words[1]],
        );
        open_unit_interval(words[0])
    }

    pub(crate) fn sequence_block(self, stream: StreamId, block: u64) -> [u32; 4] {
        let seed = [self.seed as u32, (self.seed >> 32) as u32];
        let stream = stream.0;
        philox4x32(
            [
                block as u32,
                (block >> 32) as u32,
                stream as u32,
                (stream >> 32) as u32 ^ LOSS_TAG,
            ],
            seed,
        )
    }
}

/// Caller-assigned name for an independent random stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StreamId(u64);

impl StreamId {
    /// Create a caller-assigned stream name.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return this stream's numeric name.
    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) enum NoisePurpose {
    Observe = 1,
    Forecast = 2,
    Initialize = 3,
}

/// Generate one keyed initialization value for a named parameter element.
///
/// `path_id` is [`parameter_path_id`] of the parameter's path and is the counter step; the flat
/// index is the lane. Callers hash the path once per tensor, not once per element.
pub(crate) fn parameter_uniform(
    key: NoiseKey,
    stream: StreamId,
    path_id: u64,
    flat_index: u64,
    low: f32,
    high: f32,
) -> f32 {
    let unit = key.uniform(stream, path_id, flat_index, NoisePurpose::Initialize);
    low + unit * (high - low)
}

/// 64-bit FNV-1a of a parameter path: the counter step of [`parameter_uniform`].
pub(crate) fn parameter_path_id(parameter_path: &str) -> u64 {
    parameter_path
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

pub(crate) fn open_unit_interval(word: u32) -> f32 {
    const INV_2_POW_23: f32 = 1.0 / 8_388_608.0;
    ((word >> 9) as f32 + 0.5) * INV_2_POW_23
}

const LOSS_TAG: u32 = 0x4c4f_5353;
const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

fn philox4x32(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        let p0 = u64::from(M0) * u64::from(counter[0]);
        let p1 = u64::from(M1) * u64::from(counter[2]);
        counter = [
            (p1 >> 32) as u32 ^ counter[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ counter[3] ^ key[1],
            p0 as u32,
        ];
        if round != 9 {
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
    }
    counter
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_random123_known_answer_vectors() {
        assert_eq!(
            philox4x32([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox4x32(
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    #[test]
    fn open_unit_interval_pins_exact_f32_bucket_midpoints() {
        let low = f32::from_bits(0x3380_0000);
        let middle = f32::from_bits(0x3440_0000);
        let high = f32::from_bits(0x3f7f_ffff);
        for (word, expected) in [
            (0, low),
            (1, low),
            (511, low),
            (512, middle),
            (u32::MAX - 1, high),
            (u32::MAX, high),
        ] {
            assert_eq!(open_unit_interval(word).to_bits(), expected.to_bits());
            assert!((0.0..1.0).contains(&open_unit_interval(word)));
        }
        assert_eq!(low, 2.0f32.powi(-24));
        assert_eq!(high, 1.0 - 2.0f32.powi(-24));
    }
}

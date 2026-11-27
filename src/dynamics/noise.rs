//! Explicit randomness for inference and keyed sequence losses.

use std::convert::Infallible;

use burn::tensor::{Device, Tensor, TensorData};
use rand::rand_core::{Rng, TryRng};
use rand::rngs::StdRng;

pub use crate::internal::random::{NoiseKey, StreamId};
pub(crate) use crate::internal::random::{NoisePurpose, parameter_path_id};

pub(crate) trait UniformSource {
    fn uniform_f32(&mut self) -> f32;
}

pub(crate) fn sequence_rng(noise: Noise) -> SequenceRng {
    use rand::{RngExt, SeedableRng};
    match noise {
        Noise::Compat => {
            SequenceRng::Compat(Box::new(StdRng::seed_from_u64(rand::rng().random::<u64>())))
        }
        Noise::Keyed { key, stream } => {
            SequenceRng::Keyed(Box::new(PhiloxSequence::new(key, stream)))
        }
    }
}

pub(crate) enum SequenceRng {
    Compat(Box<StdRng>),
    Keyed(Box<PhiloxSequence>),
}

impl TryRng for SequenceRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(match self {
            Self::Compat(rng) => rng.next_u32(),
            Self::Keyed(rng) => rng.next_u32(),
        })
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(match self {
            Self::Compat(rng) => rng.next_u64(),
            Self::Keyed(rng) => rng.next_u64(),
        })
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        match self {
            Self::Compat(rng) => rng.fill_bytes(dst),
            Self::Keyed(rng) => rng.fill_bytes(dst),
        }
        Ok(())
    }
}

impl UniformSource for SequenceRng {
    fn uniform_f32(&mut self) -> f32 {
        use rand::RngExt;
        match self {
            Self::Compat(rng) => rng.random::<f32>(),
            Self::Keyed(rng) => crate::internal::random::open_unit_interval(rng.next_u32()),
        }
    }
}

pub(crate) struct PhiloxSequence {
    key: NoiseKey,
    stream: StreamId,
    // `block` is the next counter after `words`; it advances when a block is fetched. Exhausting
    // all 2^64 blocks panics because rand's TryRng interface here is intentionally infallible.
    block: u64,
    words: [u32; 4],
    // Index of the next word in `words`; 4 means the next draw fetches a block.
    next: usize,
}

impl PhiloxSequence {
    fn new(key: NoiseKey, stream: StreamId) -> Self {
        Self {
            key,
            stream,
            block: 0,
            words: [0; 4],
            next: 4,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.next == 4 {
            self.words = self.key.sequence_block(self.stream, self.block);
            self.block = self
                .block
                .checked_add(1)
                .expect("keyed noise sequence block counter exhausted");
            self.next = 0;
        }
        let word = self.words[self.next];
        self.next += 1;
        word
    }

    fn next_u64(&mut self) -> u64 {
        u64::from(self.next_u32()) | (u64::from(self.next_u32()) << 32)
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(4) {
            let bytes = self.next_u32().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

pub(crate) fn inference_uniforms(
    noise: Noise,
    count: usize,
    step: u64,
    lane_offset: usize,
    purpose: NoisePurpose,
    device: &Device,
) -> Tensor<1> {
    use burn::tensor::{DType, Distribution, Tensor};
    match noise {
        Noise::Compat => Tensor::<1>::random(
            [count],
            Distribution::Uniform(0.0, 1.0),
            (device, DType::F32),
        ),
        Noise::Keyed { key, stream } => {
            let draws = (0..count)
                .map(|lane| key.uniform(stream, step, (lane_offset + lane) as u64, purpose))
                .collect::<Vec<_>>();
            Tensor::from_data(TensorData::new(draws, [count]), device)
        }
    }
}

/// Randomness for dynamics model inference and losses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Noise {
    /// Inference and transition losses draw on the device. Legacy sequence losses draw from an
    /// entropy-seeded host generator.
    Compat,
    /// Host Philox draws. Within a keyed stream, inference indexes by step, lane and purpose.
    /// Legacy sequence losses draw in consumption order.
    Keyed { key: NoiseKey, stream: StreamId },
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn open_unit_interval_uses_exact_f32_bucket_midpoints() {
        let low = f32::from_bits(0x3380_0000); // 2^-24
        let middle = f32::from_bits(0x3440_0000); // 3 * 2^-24
        let high = f32::from_bits(0x3f7f_ffff); // 1 - 2^-24
        for (word, expected) in [
            (0, low),
            (1, low),
            (511, low),
            (512, middle),
            (u32::MAX - 1, high),
            (u32::MAX, high),
        ] {
            let value = crate::internal::random::open_unit_interval(word);
            assert_eq!(value.to_bits(), expected.to_bits(), "word={word:#010x}");
            assert!(value > 0.0 && value < 1.0);
        }
        assert_eq!(low, 2.0f32.powi(-24));
        assert_eq!(high, 1.0 - 2.0f32.powi(-24));
    }
    #[test]
    fn key_is_independent_of_call_order() {
        let a = NoiseKey::new(17);
        let stream = StreamId::new(23);
        let first = a.uniform(stream, 4, 8, NoisePurpose::Observe);
        let _other = NoiseKey::new(99).uniform(StreamId::new(12), 0, 0, NoisePurpose::Observe);
        assert_eq!(
            first.to_bits(),
            a.uniform(stream, 4, 8, NoisePurpose::Observe).to_bits()
        );
        assert_ne!(
            first.to_bits(),
            a.uniform(stream, 4, 9, NoisePurpose::Observe).to_bits()
        );
        assert_ne!(
            first.to_bits(),
            a.uniform(stream, 4, 8, NoisePurpose::Forecast).to_bits()
        );
        let next_observe = a.uniform(stream, 1, 0, NoisePurpose::Observe);
        let particle_zero_forecast = a.uniform(stream, 1, 0, NoisePurpose::Forecast);
        assert_ne!(
            particle_zero_forecast.to_bits(),
            next_observe.to_bits(),
            "forecast particle zero must use a separate purpose stream from next observe"
        );
        assert_ne!(
            first.to_bits(),
            a.uniform(StreamId::new(24), 4, 8, NoisePurpose::Observe)
                .to_bits()
        );
        assert_ne!(
            a.uniform(StreamId::new(0), 4, 1, NoisePurpose::Observe)
                .to_bits(),
            a.uniform(StreamId::new(1), 4, 0, NoisePurpose::Observe)
                .to_bits()
        );
    }

    #[test]
    fn parameter_uniform_is_keyed_by_path_and_flat_index() {
        let key = NoiseKey::new(17);
        let stream = StreamId::new(23);
        let encoder = parameter_path_id("encoder.weight");
        let value = crate::internal::random::parameter_uniform(key, stream, encoder, 5, -2.0, 3.0);
        assert_eq!(
            value.to_bits(),
            crate::internal::random::parameter_uniform(key, stream, encoder, 5, -2.0, 3.0)
                .to_bits()
        );
        assert!((-2.0..=3.0).contains(&value));
        assert_ne!(
            value.to_bits(),
            crate::internal::random::parameter_uniform(key, stream, encoder, 6, -2.0, 3.0)
                .to_bits()
        );
        assert_ne!(
            value.to_bits(),
            crate::internal::random::parameter_uniform(
                key,
                stream,
                parameter_path_id("decoder.weight"),
                5,
                -2.0,
                3.0
            )
            .to_bits()
        );
        assert_ne!(
            value.to_bits(),
            key.uniform(stream, 0, 5, NoisePurpose::Observe).to_bits()
        );
        assert_ne!(
            value.to_bits(),
            key.uniform(stream, 0, 5, NoisePurpose::Forecast).to_bits()
        );
    }

    #[test]
    fn keyed_sequence_stream_uses_distinct_streams_and_stable_word_order() {
        use rand::rand_core::TryRng;
        let mut a = sequence_rng(Noise::Keyed {
            key: NoiseKey::new(17),
            stream: StreamId::new(23),
        });
        let words = [
            a.try_next_u32().unwrap(),
            a.try_next_u32().unwrap(),
            a.try_next_u32().unwrap(),
            a.try_next_u32().unwrap(),
        ];
        assert_eq!(words, [0x4885_df6a, 0xf4a2_195f, 0x05c7_5fd2, 0x1d65_814b]);
        let mut repeat = sequence_rng(Noise::Keyed {
            key: NoiseKey::new(17),
            stream: StreamId::new(23),
        });
        assert_eq!(words[0], repeat.try_next_u32().unwrap());
        let mut other = sequence_rng(Noise::Keyed {
            key: NoiseKey::new(17),
            stream: StreamId::new(24),
        });
        assert_ne!(words[0], other.try_next_u32().unwrap());
    }

    #[test]
    fn keyed_loss_uniforms_pin_conversion_stream_identity_and_cursor_advancement() {
        let noise = Noise::Keyed {
            key: NoiseKey::new(17),
            stream: StreamId::new(23),
        };
        // Pin the sequence block and documented 23-bit midpoint transform.
        let words = NoiseKey::new(17).sequence_block(StreamId::new(23), 0);
        assert_eq!(words, [0x4885_df6a, 0xf4a2_195f, 0x05c7_5fd2, 0x1d65_814b]);
        let expected_bits: Vec<_> = words
            .iter()
            .map(|word| (((word >> 9) as f32 + 0.5) * f32::from_bits(0x3400_0000)).to_bits())
            .collect();
        let mut first = sequence_rng(noise);
        let actual_bits: Vec<_> = (0..4).map(|_| first.uniform_f32().to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
        let SequenceRng::Keyed(first) = &first else {
            unreachable!();
        };
        assert_eq!((first.block, first.next), (1, 4));

        let mut repeat = sequence_rng(noise);
        assert_eq!(
            (0..4)
                .map(|_| repeat.uniform_f32().to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        let mut same_stream = sequence_rng(noise);
        let mut other = sequence_rng(Noise::Keyed {
            key: NoiseKey::new(17),
            stream: StreamId::new(24),
        });
        assert_ne!(
            same_stream.uniform_f32().to_bits(),
            other.uniform_f32().to_bits()
        );
        let mut one_draw = sequence_rng(noise);
        one_draw.uniform_f32();
        let SequenceRng::Keyed(one_draw) = one_draw else {
            unreachable!();
        };
        assert_eq!((one_draw.block, one_draw.next), (1, 1));
        let mut sequence = PhiloxSequence::new(NoiseKey::new(17), StreamId::new(23));
        assert_eq!((sequence.block, sequence.next), (0, 4));
        for _ in 0..4 {
            sequence.next_u32();
        }
        // One 4-word Philox block is consumed per four f32 draws; `block` points
        // at the next counter and `next` points just beyond the cached words.
        assert_eq!((sequence.block, sequence.next), (1, 4));
        sequence.next_u32();
        assert_eq!((sequence.block, sequence.next), (2, 1));
    }

    #[test]
    #[should_panic(expected = "keyed noise sequence block counter exhausted")]
    fn keyed_sequence_counter_exhaustion_panics_instead_of_wrapping() {
        let mut sequence = PhiloxSequence::new(NoiseKey::new(17), StreamId::new(23));
        sequence.block = u64::MAX;
        sequence.next_u32();
    }

    #[test]
    fn compat_uniform_source_is_rand_f32_sampling() {
        use rand::{RngExt, SeedableRng};
        let mut source = SequenceRng::Compat(Box::new(StdRng::seed_from_u64(71)));
        let mut reference = StdRng::seed_from_u64(71);
        for _ in 0..5 {
            assert_eq!(
                source.uniform_f32().to_bits(),
                reference.random::<f32>().to_bits()
            );
        }
    }
}

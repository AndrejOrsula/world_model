//! Categorical sampling, KL, and continuation-loss primitives shared by the model families.

use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use crate::error::ModelError;

/// Expected (soft) grouped-categorical latent: per-group class probabilities,
/// flattened to `[batch, groups*classes]`. Differentiable and low-variance — used
/// for multi-step free-running prediction (the training overshoot pass and the
/// eval rollout), where a hard sample would inject noise that compounds over the
/// horizon.
pub fn soft_latent(logits: Tensor<3>) -> Tensor<2> {
    let [b, g, c] = logits.dims();
    activation::softmax(logits, 2).reshape([b, g * c])
}

/// Mix a uniform categorical into each group's softmax and flatten the result.
///
/// `logits` has shape `[batch, groups, classes]`. The caller must provide at least one class
/// per group and a finite `unimix` in `[0.0, 1.0)`; `unimix <= 0.0` uses the plain softmax path.
pub fn soft_latent_unimix(logits: Tensor<3>, unimix: f32) -> Tensor<2> {
    if unimix <= 0.0 {
        return soft_latent(logits);
    }
    let [b, g, c] = logits.dims();
    let mixed = activation::softmax(logits, 2)
        .mul_scalar(1.0 - unimix)
        .add_scalar(unimix / c as f32);
    mixed.reshape([b, g * c])
}

/// Straight-through grouped-categorical sample with a uniform probability floor: the value is a
/// hard one-hot (no gradient), the gradient flows to the logits through `probs - probs.detach()`.
///
/// `logits` has shape `[batch, groups, classes]`. The caller must provide a matching `device`
/// and a finite `unimix` in `[0.0, 1.0)`; `unimix <= 0.0` uses the plain softmax path.
///
/// `uniform` is called exactly once per `[batch, group]` row, in row-major order, and should
/// return a sample from `[0, 1)`; each row takes the first class whose cumulative probability
/// exceeds it, or the last class with positive mass when none does (the last class if no class has
/// positive mass). No call happens when an error is returned.
/// A caller holding a `rand` generator passes `|| rng.random::<f32>()`, so this API does not
/// depend on the caller's `rand` version.
///
/// The draws are uploaded and the class is chosen on the device, so sampling reads nothing
/// back. On Flex the cumulative sum adds each row's probabilities in class order from zero,
/// the order of the host loop this replaced, so samples match it bit for bit; another
/// backend's cumulative sum may round a draw that lies within an ulp of a class boundary to
/// the neighbouring class.
///
/// # Errors
///
/// Returns [`ModelError::InvalidInput`] when `logits` has no class axis entries.
pub fn straight_through_unimix(
    logits: Tensor<3>,
    uniform: impl FnMut() -> f32,
    device: &Device,
    unimix: f32,
) -> Result<Tensor<3>, ModelError> {
    let [batch, groups, classes] = sampler_dims(&logits)?;
    let draws = std::iter::repeat_with(uniform)
        .take(batch * groups)
        .collect::<Vec<f32>>();
    let probs = categorical_probs(logits, unimix, classes);
    Ok(straight_through_from_draws(probs, draws, device))
}

/// [`straight_through_unimix`] for callers on an asynchronous path.
///
/// Sampling no longer reads probabilities back, so this returns the synchronous result, with
/// the same `uniform` call order; it remains for backends and callers written against the
/// asynchronous readback it used to need.
///
/// # Errors
///
/// As [`straight_through_unimix`].
pub async fn straight_through_unimix_async(
    logits: Tensor<3>,
    uniform: impl FnMut() -> f32,
    device: &Device,
    unimix: f32,
) -> Result<Tensor<3>, ModelError> {
    straight_through_unimix(logits, uniform, device, unimix)
}

/// Reject logits without classes before any softmax, division, or draw.
fn sampler_dims(logits: &Tensor<3>) -> Result<[usize; 3], ModelError> {
    let dims = logits.dims();
    if dims[2] == 0 {
        return Err(ModelError::InvalidInput(
            "categorical logits must have at least one class",
        ));
    }
    Ok(dims)
}

/// Per-group class probabilities, mixed with a uniform floor when `unimix > 0`.
fn categorical_probs(logits: Tensor<3>, unimix: f32, classes: usize) -> Tensor<3> {
    let probs = activation::softmax(logits, 2);
    if unimix <= 0.0 {
        return probs;
    }
    probs
        .mul_scalar(1.0 - unimix)
        .add_scalar(unimix / classes as f32)
}

/// Sample one hard class per `[batch, group]` row on the device from host draws, and attach the
/// straight-through gradient path.
fn straight_through_from_draws(probs: Tensor<3>, draws: Vec<f32>, device: &Device) -> Tensor<3> {
    let [batch, groups, _] = probs.dims();
    if draws.is_empty() {
        // An empty batch or group axis has no row to sample.
        return probs.clone() - probs.detach();
    }
    let draws = Tensor::<1>::from_data(TensorData::new(draws, [batch * groups]), device);
    let hard = sample_categorical(probs.clone().detach(), draws);
    hard + (probs.clone() - probs.detach())
}

/// Inverse-CDF categorical sample: one hard one-hot per `[batch, group]` row of `probs`
/// (`[batch, groups, classes]`) from `draws` (`[batch * groups]`, row-major).
///
/// A row takes the first class whose cumulative probability exceeds its draw, or the last class
/// with positive mass when none does (the last class if no class has positive mass), which a NaN
/// draw also selects. The value carries no gradient through the class choice.
pub(crate) fn sample_categorical(probs: Tensor<3>, draws: Tensor<1>) -> Tensor<3> {
    let [batch, groups, classes] = probs.dims();
    if classes == 1 {
        // Burn's one_hot requires at least two classes. A singleton categorical
        // is deterministic; keep the zero-gradient hard value here so callers
        // can add their own straight-through surrogate when appropriate.
        return probs.mul_scalar(0.0).add_scalar(1.0);
    }
    // Count the classes whose cumulative probability does not exceed the draw: the index of the
    // first one that does, as the host loop `draw < cumulative` chose it.
    let indices = probs
        .clone()
        .cumsum(2)
        .greater(draws.reshape([batch, groups, 1]))
        .bool_not()
        .int()
        .sum_dim(2);
    // Softmax totals can round below a high draw. Falling back to a zero-mass tail would
    // introduce impossible samples. Keep every ordinary inverse-CDF comparison unchanged.
    let class_indices =
        Tensor::<1, Int>::arange(0..classes as i64, &probs.device()).reshape([1, 1, classes]);
    // A row with no positive mass (invalid input) keeps the previous last-class fallback.
    let last_positive =
        (probs.greater_elem(0.0).int() * (class_indices.clone() + 1)).max_dim(2) - 1;
    let last_positive = last_positive
        .clone()
        .mask_fill(last_positive.equal_elem(-1), (classes - 1) as i32);
    let selected = indices
        .clone()
        .mask_where(indices.equal_elem(classes as i32), last_positive);
    // Burn's `one_hot` validates its indices through a synchronous readback, which browser
    // WebGPU cannot perform; comparing with the class indices on the device yields the same
    // exact 0.0 and 1.0 values.
    selected
        .expand([batch, groups, classes])
        .equal(class_indices.expand([batch, groups, classes]))
        .float()
}

/// Balanced KL between posteriors and priors with logits shaped
/// `[batch, groups, classes]`. The caller must provide matching shapes and
/// validate finite, nonnegative `free_bits` and finite `balance` in `[0, 1]`;
/// this function does not validate these inputs. Burn may broadcast compatible
/// tensor axes during elementwise operations, while incompatible shapes or an
/// expanded result that cannot be reshaped to `[batch]` may panic. For each
/// lane, this sums class KLs and then group KLs, clamps the resulting lane total
/// to `free_bits` independently for the dynamics and representation terms,
/// then weights them by `balance` and `1.0 - balance`, respectively. Returns
/// `[batch]` so callers can mask padded steps before reducing.
pub fn kl_balanced(
    post_logits: Tensor<3>,
    prior_logits: Tensor<3>,
    free_bits: f64,
    balance: f64,
) -> Tensor<1> {
    balanced_kl(post_logits, prior_logits, free_bits, balance, |logits| {
        activation::log_softmax(logits, 2)
    })
}

/// Unimix variant of [`kl_balanced`]. The caller must provide matching logits shapes
/// `[batch, groups, classes]` and validate finite, nonnegative `free_bits`, finite `balance` in
/// `[0, 1]`, and finite `unimix` in `[0, 1)`; these inputs are not validated here. Burn may
/// broadcast compatible axes during elementwise operations; incompatible shapes or an expanded
/// result that cannot be reshaped to `[batch]` may panic. Each distribution is
/// `(1-u)·softmax + u/classes`, matching the categoricals used by [`straight_through_unimix`] and
/// `OneHot(logits, unimix)`. It uses the same per-lane class and group sums, separate `free_bits`
/// clamps, and `balance` weighting as [`kl_balanced`]. Detaching happens on the logits, before
/// mixing. `unimix <= 0.0` short-circuits to [`kl_balanced`] VERBATIM (byte-identical).
pub fn kl_balanced_unimix(
    post_logits: Tensor<3>,
    prior_logits: Tensor<3>,
    free_bits: f64,
    balance: f64,
    unimix: f32,
) -> Tensor<1> {
    if unimix <= 0.0 {
        return kl_balanced(post_logits, prior_logits, free_bits, balance);
    }
    let [_, _, c] = post_logits.dims();
    balanced_kl(post_logits, prior_logits, free_bits, balance, |logits| {
        activation::softmax(logits, 2)
            .mul_scalar(1.0 - unimix)
            .add_scalar(unimix / c as f32)
            .log()
    })
}

/// The balanced, free-bits KL behind [`kl_balanced`] and [`kl_balanced_unimix`], with `log_probs`
/// mapping `[batch, groups, classes]` logits to per-class log-probabilities.
fn balanced_kl(
    post_logits: Tensor<3>,
    prior_logits: Tensor<3>,
    free_bits: f64,
    balance: f64,
    log_probs: impl Fn(Tensor<3>) -> Tensor<3>,
) -> Tensor<1> {
    let [b, _, _] = post_logits.dims();
    // per-(batch,group) KL over the class dim, then summed over groups -> [b,1,1].
    let kl = |p_logits: Tensor<3>, q_logits: Tensor<3>| -> Tensor<3> {
        let logp = log_probs(p_logits);
        let logq = log_probs(q_logits);
        let p = logp.clone().exp();
        (p * (logp - logq)).sum_dim(2).sum_dim(1)
    };
    let dynamics = kl(post_logits.clone().detach(), prior_logits.clone()).clamp_min(free_bits);
    let representation = kl(post_logits, prior_logits.detach()).clamp_min(free_bits);
    (dynamics.mul_scalar(balance) + representation.mul_scalar(1.0 - balance)).reshape([b])
}

/// Numerically-stable BCE-with-logits, per lane `[batch]`. The rare terminal
/// (target 0, "fall") class is upweighted by `pos_weight` so it isn't drowned by
/// the many surviving steps.
///
/// The caller must provide matching `[batch, width]` tensors with `width > 0` (an empty width
/// averages over nothing and yields NaN), finite binary targets (`0.0` or
/// `1.0`), and a finite nonnegative `pos_weight`; this function does not validate these inputs.
/// Burn may broadcast compatible tensor axes during elementwise operations, while incompatible
/// shapes or an expanded result that cannot be reshaped to `[batch]` may panic. The loss is
/// averaged over the `width` axis, so each lane returns the mean over its continuation entries.
/// The class weight scales the whole BCE term, so a soft target is not a per-class weighting.
pub fn continue_bce(logit: Tensor<2>, target: Tensor<2>, pos_weight: f64) -> Tensor<1> {
    let [batch, _] = logit.dims();
    // bce = max(l,0) - l*t + log(1 + exp(-|l|))
    let stable = logit.clone().abs().neg().exp().add_scalar(1.0).log();
    let bce = activation::relu(logit.clone()) - logit * target.clone() + stable;
    // weight = 1 + (pos_weight-1)*(1-target)  -> falls weighted up
    let weight = target
        .neg()
        .add_scalar(1.0)
        .mul_scalar(pos_weight - 1.0)
        .add_scalar(1.0);
    (bce * weight).mean_dim(1).reshape([batch])
}

#[cfg(all(test, feature = "flex"))]
mod soft_unimix_tests {
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread;
    use std::thread::Thread;

    use burn::tensor::{Device, Tensor, TensorData};
    use rand::rngs::StdRng;
    use rand::{Rng, RngExt, SeedableRng};

    use super::{
        ModelError, categorical_probs, sample_categorical, soft_latent_unimix,
        straight_through_unimix, straight_through_unimix_async,
    };

    #[test]
    fn categorical_row_without_positive_mass_keeps_the_last_class() {
        let device = Device::flex();
        let probs = Tensor::<3>::zeros([1, 1, 3], &device);
        let draws = Tensor::<1>::from_data(TensorData::new(vec![0.5_f32], [1]), &device);
        let sample = sample_categorical(probs, draws)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(sample, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn categorical_roundoff_never_selects_zero_mass_tail() {
        let device = Device::flex();
        let draw = 1.0 - 2.0_f32.powi(-24);
        // Softmax underflows the final class to zero with unimix disabled.
        let mut found = false;
        for index in 1..1000 {
            let logits = Tensor::from_data(
                TensorData::new(vec![0.0, -(index as f32) / 100.0, -1000.0], [1, 1, 3]),
                &device,
            );
            let probs = categorical_probs(logits.clone(), 0.0, 3);
            let values = probs.into_data().try_to_vec::<f32>().unwrap();
            if values.iter().sum::<f32>() < draw {
                found = true;
                let mut draws = 0;
                let result = straight_through_unimix(
                    logits,
                    || {
                        draws += 1;
                        draw
                    },
                    &device,
                    0.0,
                )
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
                assert_eq!(draws, 1);
                assert_eq!(
                    result[2], 0.0,
                    "roundoff selected zero-probability last class"
                );
                assert_eq!(result[1], 1.0);
                break;
            }
        }
        assert!(found, "fixture must exhibit a total below the forced draw");
    }

    #[test]
    fn soft_latent_unimix_matches_hand_computed_formula() {
        let device = Device::flex();
        let result = soft_latent_unimix(
            Tensor::from_data(TensorData::new(vec![3.0f32.ln(), 0.0], [1, 1, 2]), &device),
            0.25,
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        assert!((result[0] - 0.6875).abs() < 1e-6);
        assert!((result[1] - 0.3125).abs() < 1e-6);
    }

    #[test]
    fn async_sampler_matches_sync_values_and_rng_draw_order() {
        let device = Device::flex();
        let logits = Tensor::from_data(
            TensorData::new(
                vec![
                    0.1f32, -0.4, 1.1, 0.8, 0.2, -0.3, -0.7, 0.9, 0.0, 0.2, -0.1, 0.5,
                ],
                [2, 2, 3],
            ),
            &device,
        );

        for unimix in [0.0, 0.25] {
            let mut sync_rng = StdRng::seed_from_u64(71);
            let sync = straight_through_unimix(
                logits.clone(),
                || sync_rng.random::<f32>(),
                &device,
                unimix,
            )
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

            let mut async_rng = StdRng::seed_from_u64(71);
            let asynchronous = block_on(straight_through_unimix_async(
                logits.clone(),
                || async_rng.random::<f32>(),
                &device,
                unimix,
            ))
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

            assert_eq!(asynchronous, sync, "unimix={unimix}");
            assert_eq!(async_rng.next_u64(), sync_rng.next_u64(), "unimix={unimix}");
        }
    }

    #[test]
    fn samplers_reject_zero_classes_before_drawing() {
        let device = Device::flex();
        let empty =
            || Tensor::<3>::from_data(TensorData::new(Vec::<f32>::new(), [2, 1, 0]), &device);
        let expected = Some(ModelError::InvalidInput(
            "categorical logits must have at least one class",
        ));
        for unimix in [0.0, 0.25] {
            let mut rng = StdRng::seed_from_u64(3);
            let mut untouched = StdRng::seed_from_u64(3);
            assert_eq!(
                straight_through_unimix(empty(), || rng.random::<f32>(), &device, unimix).err(),
                expected
            );
            let mut draws = 0;
            assert_eq!(
                block_on(straight_through_unimix_async(
                    empty(),
                    || {
                        draws += 1;
                        0.5
                    },
                    &device,
                    unimix
                ))
                .err(),
                expected
            );
            assert_eq!(draws, 0);
            assert_eq!(rng.next_u64(), untouched.next_u64());
        }
    }

    /// Fixed-input oracle: seeded draws through the uniform closure pin both samplers' draws and
    /// samples, recorded from the host-sampling implementation before device sampling.
    #[test]
    fn straight_through_samplers_match_the_recorded_oracle() {
        fn fnv(hash: &mut u64, word: u32) {
            for byte in word.to_le_bytes() {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn digest(words: &[u32]) -> u64 {
            let mut hash = 0xcbf2_9ce4_8422_2325;
            for word in words {
                fnv(&mut hash, *word);
            }
            hash
        }
        let device = Device::flex();
        let values = (0..24)
            .map(|index| (index as f32 * 0.37 + 0.4).sin() * 2.5)
            .collect::<Vec<_>>();
        let logits = Tensor::<3>::from_data(TensorData::new(values, [2, 3, 4]), &device);
        let mut report = String::new();
        for unimix in [0.0, 0.3] {
            let mut rng = StdRng::seed_from_u64(21);
            let mut draws = Vec::new();
            let sampled = straight_through_unimix(
                logits.clone(),
                || {
                    let value = rng.random::<f32>();
                    draws.push(value.to_bits());
                    value
                },
                &device,
                unimix,
            )
            .unwrap();
            let mut rng = StdRng::seed_from_u64(21);
            let mut async_draws = Vec::new();
            let sampled_async = block_on(straight_through_unimix_async(
                logits.clone(),
                || {
                    let value = rng.random::<f32>();
                    async_draws.push(value.to_bits());
                    value
                },
                &device,
                unimix,
            ))
            .unwrap();
            assert_eq!(async_draws, draws);
            let words = |tensor: Tensor<3>| {
                tensor
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let sampled = words(sampled);
            assert_eq!(words(sampled_async), sampled);
            report.push_str(&format!(
                "unimix={unimix} draws={} draw_digest={:016x} sample={:016x}\n",
                draws.len(),
                digest(&draws),
                digest(&sampled)
            ));
        }
        println!("{report}");
        crate::internal::golden::assert_report(
            "straight-through samplers",
            &report,
            &[
                (
                    "x86_64-fma",
                    "\
                     unimix=0 draws=6 draw_digest=d7b78f563fd93494 sample=d16460c0173ef895\n\
                     unimix=0.3 draws=6 draw_digest=d7b78f563fd93494 sample=4d39b4334544eb95\n",
                ),
                (
                    "aarch64-neon",
                    "\
                     unimix=0 draws=6 draw_digest=d7b78f563fd93494 sample=d16460c0173ef895\n\
                     unimix=0.3 draws=6 draw_digest=d7b78f563fd93494 sample=4d39b4334544eb95\n",
                ),
            ],
        );
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        struct ThreadWake(Thread);
        impl Wake for ThreadWake {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }

        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => thread::park(),
            }
        }
    }
}

#[cfg(all(test, feature = "flex"))]
mod categorical_boundary_tests {
    use burn::tensor::{Device, Tensor, TensorData};

    use super::sample_categorical;

    #[test]
    fn inverse_cdf_class_boundaries_select_the_following_class() {
        let device = Device::flex();
        let probabilities = Tensor::from_data(
            TensorData::new([0.25f32, 0.5, 0.25].repeat(5), [1, 5, 3]),
            &device,
        );
        let draws = Tensor::from_data(
            TensorData::new(vec![0.249, 0.25, 0.749, 0.75, 0.999], [5]),
            &device,
        );
        let result = sample_categorical(probabilities, draws)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            result,
            vec![
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            ]
        );
    }

    #[test]
    fn singleton_categorical_is_the_deterministic_one_class_value() {
        let device = Device::flex();
        let probabilities = Tensor::from_data(TensorData::new(vec![1.0; 6], [2, 3, 1]), &device);
        let draws = Tensor::from_data(TensorData::new(vec![0.0; 6], [6]), &device);
        let result = sample_categorical(probabilities, draws)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(result, vec![1.0; 6]);
    }

    #[test]
    fn nan_and_saturating_draws_select_the_last_class_like_the_host_loop() {
        let device = Device::flex();
        let probabilities = Tensor::from_data(
            TensorData::new([0.25f32, 0.5, 0.25].repeat(3), [1, 3, 3]),
            &device,
        );
        let draws = Tensor::from_data(TensorData::new(vec![f32::NAN, 1.0, -0.5], [3]), &device);
        let result = sample_categorical(probabilities, draws)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(result, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    }
}

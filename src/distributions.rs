#![allow(deprecated)]

//! Categorical sampling, KL, and continuation-loss primitives shared by the model families.

use burn::tensor::activation::{log_softmax, relu, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use rand::RngExt;
use rand::rand_core::RngCore;

/// Straight-through grouped-categorical sample: the value is a hard one-hot (no
/// gradient), the gradient flows to the logits through `probs - probs.detach()`.
/// `logits` and the result are `[batch, groups, classes]`.
///
/// The caller must provide at least one class per group and a device matching `logits`.
pub fn straight_through<R: RngCore + ?Sized>(
    logits: Tensor<3>,
    rng: &mut R,
    device: &Device,
) -> Tensor<3> {
    let [b, g, c] = logits.dims();
    let probs = softmax(logits, 2);
    let flat = probs
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("probs export");
    let onehot = sample_onehot(&flat, b * g, c, || rng.random::<f32>());
    let hard = Tensor::<3>::from_data(TensorData::new(onehot, [b, g, c]), device);
    hard + (probs.clone() - probs.detach())
}

/// Expected (soft) grouped-categorical latent: per-group class probabilities,
/// flattened to `[batch, groups*classes]`. Differentiable and low-variance — used
/// for multi-step free-running prediction (the training overshoot pass and the
/// eval rollout), where a hard sample would inject noise that compounds over the
/// horizon.
pub fn soft_latent(logits: Tensor<3>) -> Tensor<2> {
    let [b, g, c] = logits.dims();
    softmax(logits, 2).reshape([b, g * c])
}

/// Mix a uniform categorical into each group's softmax and flatten the result.
///
/// `logits` has shape `[batch, groups, classes]`. The caller must provide at least one class
/// per group and a finite `unimix` in `0.0..=1.0`; `unimix <= 0.0` uses the plain softmax path.
pub fn soft_latent_unimix(logits: Tensor<3>, unimix: f32) -> Tensor<2> {
    if unimix <= 0.0 {
        return soft_latent(logits);
    }
    let [b, g, c] = logits.dims();
    let mixed = softmax(logits, 2)
        .mul_scalar(1.0 - unimix)
        .add_scalar(unimix / c as f32);
    mixed.reshape([b, g * c])
}

/// Straight-through grouped-categorical sample with a uniform probability floor.
///
/// `logits` has shape `[batch, groups, classes]`. The caller must provide at least one class
/// per group, a matching `device`, and a finite `unimix` in `0.0..=1.0`.
pub fn straight_through_unimix(
    logits: Tensor<3>,
    rng: &mut (impl RngCore + ?Sized),
    device: &Device,
    unimix: f32,
) -> Tensor<3> {
    if unimix <= 0.0 {
        return straight_through(logits, rng, device);
    }
    let [b, g, c] = logits.dims();
    let probs = softmax(logits, 2)
        .mul_scalar(1.0 - unimix)
        .add_scalar(unimix / c as f32);
    let flat = probs
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("probs export");
    let onehot = sample_onehot(&flat, b * g, c, || rng.random::<f32>());
    let hard = Tensor::<3>::from_data(TensorData::new(onehot, [b, g, c]), device);
    hard + (probs.clone() - probs.detach())
}

/// Asynchronously read probabilities for the straight-through grouped-categorical sample.
///
/// This preserves the synchronous sampler's row order and RNG draw order while allowing
/// backends without synchronous tensor readback.
///
/// The caller must provide logits with at least one class per group, a matching `device`, and a
/// finite `unimix` in `0.0..=1.0`. Backend read failures are returned as Burn execution errors.
pub async fn straight_through_unimix_async(
    logits: Tensor<3>,
    rng: &mut (impl RngCore + ?Sized),
    device: &Device,
    unimix: f32,
) -> Result<Tensor<3>, burn::tensor::ExecutionError> {
    let [b, g, c] = logits.dims();
    let probs = if unimix <= 0.0 {
        softmax(logits, 2)
    } else {
        softmax(logits, 2)
            .mul_scalar(1.0 - unimix)
            .add_scalar(unimix / c as f32)
    };
    let flat = probs
        .clone()
        .into_data_async()
        .await?
        .try_to_vec::<f32>()
        .expect("softmax probability data is f32");
    let onehot = sample_onehot(&flat, b * g, c, || rng.random::<f32>());
    let hard = Tensor::<3>::from_data(TensorData::new(onehot, [b, g, c]), device);
    Ok(hard + (probs.clone() - probs.detach()))
}

/// Sequence-loss sampler variant with a caller-selected uniform conversion.
pub(crate) fn straight_through_unimix_with_uniform(
    logits: Tensor<3>,
    device: &Device,
    unimix: f32,
    mut uniform: impl FnMut() -> f32,
) -> Tensor<3> {
    if unimix <= 0.0 {
        let [b, g, c] = logits.dims();
        let probs = softmax(logits, 2);
        let flat = probs
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("probs export");
        let onehot = sample_onehot(&flat, b * g, c, &mut uniform);
        let hard = Tensor::<3>::from_data(TensorData::new(onehot, [b, g, c]), device);
        return hard + (probs.clone() - probs.detach());
    }
    let [b, g, c] = logits.dims();
    let probs = softmax(logits, 2)
        .mul_scalar(1.0 - unimix)
        .add_scalar(unimix / c as f32);
    let flat = probs
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("probs export");
    let onehot = sample_onehot(&flat, b * g, c, &mut uniform);
    let hard = Tensor::<3>::from_data(TensorData::new(onehot, [b, g, c]), device);
    hard + (probs.clone() - probs.detach())
}

/// Draw one hard one-hot sample per row of flattened class probabilities.
fn sample_onehot(
    flat: &[f32],
    rows: usize,
    classes: usize,
    mut uniform: impl FnMut() -> f32,
) -> Vec<f32> {
    let mut onehot = vec![0.0f32; rows * classes];
    for row in 0..rows {
        let weights = &flat[row * classes..row * classes + classes];
        let threshold = uniform();
        let mut cumulative = 0.0f32;
        let mut chosen = classes - 1;
        for (k, p) in weights.iter().enumerate() {
            cumulative += *p;
            if threshold < cumulative {
                chosen = k;
                break;
            }
        }
        onehot[row * classes + chosen] = 1.0;
    }
    onehot
}

/// KL(post‖prior) summed over groups (one budget for the latent) with KL
/// balancing + free bits, returned PER LANE as `[batch]` so the caller can mask
/// padded steps before reducing.
pub fn kl_balanced(
    post_logits: Tensor<3>,
    prior_logits: Tensor<3>,
    free_bits: f64,
    balance: f64,
) -> Tensor<1> {
    balanced_kl(post_logits, prior_logits, free_bits, balance, |logits| {
        log_softmax(logits, 2)
    })
}

/// Unimix variant of [`kl_balanced`]: both sides are the `(1-u)·softmax + u/classes`
/// categoricals the latent is sampled from ([`straight_through_unimix`]; a
/// `OneHot(logits, unimix)`), so the KL measures the distributions actually in use. Detaching
/// happens on the logits, before mixing. `unimix <= 0.0` short-circuits to
/// [`kl_balanced`] VERBATIM (byte-identical).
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
        softmax(logits, 2)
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
/// The caller must provide matching `[batch, width]` tensors, finite targets in `0.0..=1.0`,
/// and a finite nonnegative `pos_weight`.
pub fn continue_bce(logit: Tensor<2>, target: Tensor<2>, pos_weight: f64) -> Tensor<1> {
    let [batch, _] = logit.dims();
    // bce = max(l,0) - l*t + log(1 + exp(-|l|))
    let stable = logit.clone().abs().neg().exp().add_scalar(1.0).log();
    let bce = relu(logit.clone()) - logit * target.clone() + stable;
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
    use super::*;
    use burn::tensor::{Device, TensorData};
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::{
        future::Future,
        sync::Arc,
        task::{Context, Poll, Wake, Waker},
        thread,
    };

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
            let sync = straight_through_unimix(logits.clone(), &mut sync_rng, &device, unimix)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            let mut async_rng = StdRng::seed_from_u64(71);
            let asynchronous = block_on(straight_through_unimix_async(
                logits.clone(),
                &mut async_rng,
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

    fn block_on<F: Future>(future: F) -> F::Output {
        struct ThreadWake(thread::Thread);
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

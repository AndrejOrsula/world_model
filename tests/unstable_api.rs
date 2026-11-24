#![cfg(feature = "flex")]

mod common;

use std::task::{Context, Poll, Waker};

use burn::module::{Module, ModuleVisitor, Param};
#[cfg(feature = "training")]
use burn::tensor::Gradients;
use burn::tensor::{Device, Tensor, TensorData};
use common::FlexRngGuard;
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use world_model::error::{ConfigError, ModelError};
use world_model::unstable;
use world_model::unstable::{
    ConvEncoder, Dynamics, DynamicsConfig, GruCell, LatentEncoder, MixedComponentDescriptor,
    MixedEncoder, MixedPart, MixedPixelsPart, MixedStatePart, Mlp, SeqLosses, SequenceInputs,
    Twohot, TwohotError,
};

struct Values(Vec<f32>);

impl ModuleVisitor for Values {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.extend(
            param
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("parameter data should convert to f32"),
        );
    }
}

fn parameter_values(mlp: &Mlp) -> Vec<f32> {
    let mut values = Values(Vec::new());
    mlp.visit(&mut values);
    values.0
}

fn value_bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

#[test]
fn mlp_soft_update_blends_every_parameter_toward_the_live_network() {
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();
    let target = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let live = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let before = parameter_values(&target);
    let toward = parameter_values(&live);
    assert_eq!(before.len(), 3 * 4 + 4 + 4 * 2 + 2);

    for tau in [0.0_f32, 0.25, 1.0] {
        let blended = target.clone().soft_update(&live, tau).unwrap();
        let expected: Vec<f32> = before
            .iter()
            .zip(&toward)
            .map(|(target, live)| target * tau + live * (1.0 - tau))
            .collect();
        assert_eq!(
            value_bits(&parameter_values(&blended)),
            value_bits(&expected),
            "tau {tau}"
        );
    }
    assert_eq!(parameter_values(&live), toward);
}

#[test]
fn mlp_soft_update_refuses_what_it_cannot_blend() {
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();
    let target = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let live = Mlp::try_new_compat(3, 4, 2, &device).unwrap();

    for tau in [-0.1_f32, 1.1, f32::NAN, f32::INFINITY] {
        assert_eq!(
            target.clone().soft_update(&live, tau).err(),
            Some(ModelError::InvalidInput(
                "soft update tau must be between 0 and 1"
            )),
            "tau {tau}"
        );
    }
    for (other, expected, actual) in [
        (Mlp::try_new_compat(5, 4, 2, &device), [3, 4], [5, 4]),
        (Mlp::try_new_compat(3, 4, 5, &device), [4, 2], [4, 5]),
    ] {
        assert_eq!(
            target.clone().soft_update(&other.unwrap(), 0.5).err(),
            Some(ModelError::Shape {
                field: "soft update live network",
                expected: expected.to_vec(),
                actual: actual.to_vec(),
            })
        );
    }
}

#[cfg(feature = "training")]
#[test]
fn mlp_soft_update_is_detached_and_stays_on_one_device() {
    struct GradientCount<'a> {
        gradients: &'a Gradients,
        count: usize,
    }

    impl ModuleVisitor for GradientCount<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.count += usize::from(param.val().grad(self.gradients).is_some());
        }
    }

    let _rng = FlexRngGuard::lock();
    let device = Device::flex().autodiff();
    let target = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let live = Mlp::try_new_compat(3, 4, 2, &device).unwrap();

    let input = Tensor::<2>::ones([1, 3], &device).require_grad();
    let blended = target.soft_update(&live, 0.5).unwrap();
    let gradients = blended.forward(input.clone()).sum().backward();
    let mut through_live = GradientCount {
        gradients: &gradients,
        count: 0,
    };
    live.visit(&mut through_live);
    assert_eq!(through_live.count, 0);

    let gradients = live.forward(input).sum().backward();
    let mut control = GradientCount {
        gradients: &gradients,
        count: 0,
    };
    live.visit(&mut control);
    assert_eq!(control.count, 4);

    let inference = Mlp::try_new_compat(3, 4, 2, &Device::flex()).unwrap();
    assert_eq!(
        inference.soft_update(&live, 0.5).err(),
        Some(ModelError::DeviceMismatch)
    );
}

#[test]
fn shared_primitives_are_reachable_through_unstable() {
    assert!((unstable::symexp(unstable::symlog(-3.0)) - -3.0).abs() < 1e-5);

    let codec = Twohot::new(3, 2.0);
    let mut encoded = vec![0.0; codec.bins()];
    codec.encode_into(0.0, &mut encoded).unwrap();
    assert_eq!(encoded, [0.0, 1.0, 0.0]);
    assert_eq!(codec.decode(&encoded), 0.0);

    let device = Device::flex();
    let logits = Tensor::from_data(TensorData::new(vec![0.0, 1.0], [1, 1, 2]), &device);
    let soft = unstable::soft_latent_unimix(logits.clone(), 0.1);
    assert_eq!(soft.dims(), [1, 2]);

    let mut rng = rand::rng();
    let sampled =
        unstable::straight_through_unimix(logits.clone(), || rng.random::<f32>(), &device, 0.1)
            .unwrap();
    assert_eq!(sampled.dims(), [1, 1, 2]);

    let continuation = unstable::continue_bce(
        Tensor::from_data(TensorData::new(vec![0.0], [1, 1]), &device),
        Tensor::from_data(TensorData::new(vec![1.0], [1, 1]), &device),
        1.0,
    );
    assert_eq!(continuation.dims(), [1]);
    assert!(continuation.into_data().try_to_vec::<f32>().unwrap()[0].is_finite());
}

#[test]
fn checked_compat_constructors_build_all_primitive_and_mixed_variants() {
    // The compatibility constructors draw from Flex's global RNG; the seed fixes the parameters
    // the nonzero-output assertions see.
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();
    device.seed(17);
    let mlp = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let gru = GruCell::try_new_compat(2, 3, &device).unwrap();
    let conv = ConvEncoder::try_new_compat(1, 4, 4, 2, &device).unwrap();
    let mixed = MixedEncoder::try_new_compat(
        &[
            MixedComponentDescriptor::State { offset: 0, dim: 2 },
            MixedComponentDescriptor::Pixels {
                offset: 2,
                channels: 1,
                height: 4,
                width: 4,
            },
        ],
        18,
        4,
        2,
        &device,
    )
    .unwrap();

    let vector = Tensor::from_data(TensorData::new(vec![1.0, -2.0, 3.0], [1, 3]), &device);
    let mlp_first = mlp.forward(vector.clone());
    let mlp_second = mlp.forward(vector);
    assert_eq!(mlp_first.dims(), [1, 2]);
    assert_ne!(values(mlp_first.clone()), [0.0, 0.0]);
    assert_eq!(values(mlp_first), values(mlp_second));

    let x = Tensor::from_data(TensorData::new(vec![1.0, -0.5], [1, 2]), &device);
    let h = Tensor::from_data(TensorData::new(vec![0.25, -0.75, 1.5], [1, 3]), &device);
    let next = gru.step(x, h);
    assert_eq!(next.dims(), [1, 3]);
    assert_nonzero(next);

    let image_values: Vec<f32> = (0..16).map(|n| n as f32 / 8.0 - 1.0).collect();
    let image = Tensor::from_data(TensorData::new(image_values.clone(), [1, 16]), &device);
    let pixels = conv.forward_flat(image);
    assert_eq!(pixels.dims(), [1, 2]);
    assert_nonzero(pixels);

    let mixed_values = [1.0, -0.5].into_iter().chain(image_values).collect();
    let observation = Tensor::from_data(TensorData::new(mixed_values, [1, 18]), &device);
    let mixed_encoder = LatentEncoder::Mixed(mixed);
    let encoded = mixed_encoder.forward(observation);
    assert_eq!(encoded.dims(), [1, 2]);
    assert_nonzero(encoded);
}

#[cfg(feature = "training")]
#[test]
fn compat_primitive_outputs_keep_attached_input_gradients() {
    // Unseeded, Flex draws these parameters from entropy, and about one draw in sixteen leaves all
    // four of the `Mlp`'s hidden `ReLU` units inactive for its input: that input gradient is then
    // correctly zero, and the test failed. The seed fixes the draws, and the guard keeps every
    // other test of this binary from drawing between the seed and the last constructor.
    let _rng = FlexRngGuard::lock();
    let device = Device::flex().autodiff();
    device.seed(94);
    let mlp = Mlp::try_new_compat(3, 4, 2, &device).unwrap();
    let input =
        Tensor::from_data(TensorData::new(vec![3.0, 2.0, 1.0], [1, 3]), &device).require_grad();
    let gradients = mlp.forward(input.clone()).sum().backward();
    assert_gradient("Mlp", input.grad(&gradients).unwrap());

    let gru = GruCell::try_new_compat(2, 3, &device).unwrap();
    let input = Tensor::from_data(TensorData::new(vec![1.0, 2.0], [1, 2]), &device).require_grad();
    let hidden = Tensor::from_data(TensorData::new(vec![0.5, 1.5, 2.5], [1, 3]), &device);
    let gradients = gru.step(input.clone(), hidden).sum().backward();
    assert_gradient("GruCell", input.grad(&gradients).unwrap());

    let conv = ConvEncoder::try_new_compat(1, 4, 4, 2, &device).unwrap();
    let image = Tensor::from_data(
        TensorData::new((0..16).map(|n| n as f32 / 8.0 + 0.25).collect(), [1, 16]),
        &device,
    )
    .require_grad();
    let gradients = conv.forward_flat(image.clone()).sum().backward();
    assert_gradient("ConvEncoder", image.grad(&gradients).unwrap());

    let mixed = MixedEncoder::try_new_compat(
        &[
            MixedComponentDescriptor::State { offset: 0, dim: 2 },
            MixedComponentDescriptor::Pixels {
                offset: 2,
                channels: 1,
                height: 4,
                width: 4,
            },
        ],
        18,
        4,
        2,
        &device,
    )
    .unwrap();
    let observation = Tensor::from_data(
        TensorData::new(
            vec![1.0, 2.0]
                .into_iter()
                .chain((0..16).map(|n| n as f32 / 8.0 + 0.25))
                .collect(),
            [1, 18],
        ),
        &device,
    )
    .require_grad();
    let gradients = mixed.forward(observation.clone()).sum().backward();
    assert_gradient("MixedEncoder", observation.grad(&gradients).unwrap());
}

#[test]
fn checked_compat_constructors_refuse_invalid_or_unrepresentable_shapes() {
    let device = Device::flex();
    assert!(Mlp::try_new_compat(0, 2, 1, &device).is_err());
    assert!(Mlp::try_new_compat(usize::MAX, 2, 1, &device).is_err());
    assert!(Mlp::try_new_compat(isize::MAX as usize / 4, 1, 1, &device).is_err());
    assert!(GruCell::try_new_compat(usize::MAX, 1, &device).is_err());
    assert!(ConvEncoder::try_new_compat(1, usize::MAX, 1, 1, &device).is_err());
    assert!(
        MixedEncoder::try_new_compat(
            &[MixedComponentDescriptor::State { offset: 1, dim: 2 }],
            3,
            2,
            1,
            &device,
        )
        .is_err()
    );
    assert!(
        MixedEncoder::try_new_compat(
            &[MixedComponentDescriptor::Pixels {
                offset: 0,
                channels: usize::MAX,
                height: 2,
                width: 1,
            }],
            1,
            2,
            1,
            &device,
        )
        .is_err()
    );
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data should convert to f32")
}

fn assert_nonzero<const D: usize>(tensor: Tensor<D>) {
    let values = values(tensor);
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values.iter().any(|value| value.abs() > 1.0e-8));
}

#[cfg(feature = "training")]
fn assert_gradient<const D: usize>(primitive: &str, gradient: Tensor<D>) {
    let values = values(gradient);
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{primitive}: non-finite input gradient {values:?}"
    );
    assert!(
        values.iter().any(|value| value.abs() > 1.0e-8),
        "{primitive}: zero input gradient {values:?}"
    );
}

#[test]
fn unstable_entry_points_return_errors_for_inputs_their_types_allow() {
    // The successful `Dynamics::new` below draws its parameters from Flex's global RNG.
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();

    let empty = Tensor::<3>::from_data(TensorData::new(Vec::<f32>::new(), [1, 2, 0]), &device);
    let mut rng = StdRng::seed_from_u64(5);
    assert_eq!(
        unstable::straight_through_unimix(empty, || rng.random::<f32>(), &device, 0.0).err(),
        Some(ModelError::InvalidInput(
            "categorical logits must have at least one class"
        ))
    );

    let codec = Twohot::try_new(3, 2.0).unwrap();
    let mut encoded = [0.0; 3];
    assert_eq!(
        codec.encode_into(f32::NAN, &mut encoded),
        Err(TwohotError::NonFiniteTarget)
    );
    assert_eq!(encoded, [0.0; 3]);

    let mut overflowing = DynamicsConfig::default();
    overflowing.groups = usize::MAX;
    overflowing.classes = 2;
    assert_eq!(
        overflowing.latent_dim(),
        Err(ConfigError::DimensionOverflow {
            field: "latent width"
        })
    );
    assert_eq!(
        Dynamics::new(&overflowing, &device).err(),
        Some(ConfigError::DimensionOverflow {
            field: "latent width"
        })
    );
    let mut no_classes = DynamicsConfig::default();
    no_classes.classes = 0;
    assert_eq!(
        Dynamics::new(&no_classes, &device).err(),
        Some(ConfigError::Invalid {
            field: "classes",
            reason: "must be nonzero"
        })
    );
    let mut mismatched_pixels = DynamicsConfig::default();
    mismatched_pixels.pixel = Some((1, 2, 2));
    mismatched_pixels.obs_dim = 5;
    assert_eq!(
        Dynamics::new(&mismatched_pixels, &device).err(),
        Some(ConfigError::Invalid {
            field: "pixel",
            reason: "channels * height * width must equal obs_dim"
        })
    );
    let mut flat_grid = DynamicsConfig::default();
    flat_grid.reward_bins = 2;
    flat_grid.reward_symlog_range = 0.0;
    assert!(matches!(
        Dynamics::new(&flat_grid, &device),
        Err(ConfigError::Invalid {
            field: "reward_symlog_range",
            ..
        })
    ));
    let mut wide_head = DynamicsConfig::default();
    wide_head.n_actions = usize::MAX;
    assert!(matches!(
        Dynamics::new(&wide_head, &device),
        Err(ConfigError::DimensionOverflow { .. })
    ));

    let mut config = DynamicsConfig::default();
    config.reward_bins = 5;
    let model = Dynamics::new(&config, &device).unwrap();
    let steps = 3;
    let observations = Tensor::<3>::zeros([1, steps, config.obs_dim], &device);
    let actions = Tensor::<3>::zeros([1, steps, config.n_actions], &device);
    assert_eq!(
        unstable::model_horizon_error(&model, &config, &observations, &actions, 0, 2, &device)
            .err(),
        Some(ModelError::InvalidInput(
            "model horizon warmup must be nonzero"
        ))
    );
    assert!(matches!(
        unstable::model_horizon_error(&model, &config, &observations, &actions, 2, 2, &device),
        Err(ModelError::Shape {
            field: "observations",
            ..
        })
    ));
    let (rolled, frozen) =
        unstable::model_horizon_error(&model, &config, &observations, &actions, 1, 2, &device)
            .unwrap();
    assert_eq!((rolled.len(), frozen.len()), (2, 2));

    let rewards = Tensor::<3>::from_data(
        TensorData::new(vec![0.5, f32::NAN, 0.25], [1, 3, 1]),
        &device,
    );
    let continues = Tensor::<3>::ones([1, steps, 1], &device);
    let mask = Tensor::<2>::ones([1, steps], &device);
    let mut rng = StdRng::seed_from_u64(9);
    assert_eq!(
        unstable::run_sequence(
            &model,
            &config,
            SequenceInputs {
                observations: &observations,
                actions: &actions,
                rewards: &rewards,
                continues: &continues,
                mask: &mask,
            },
            1,
            || rng.random::<f32>(),
            &device,
        )
        .err(),
        Some(ModelError::InvalidInput(
            "legacy reward target must be finite"
        ))
    );

    let narrow_actions = Tensor::<3>::zeros([1, steps, config.n_actions + 1], &device);
    assert_eq!(
        unstable::model_horizon_error(
            &model,
            &config,
            &observations,
            &narrow_actions,
            1,
            2,
            &device
        )
        .err(),
        Some(ModelError::Shape {
            field: "actions",
            expected: vec![1, steps, config.n_actions],
            actual: vec![1, steps, config.n_actions + 1],
        })
    );
    let short_mask = Tensor::<2>::ones([1, steps - 1], &device);
    let mut rng = StdRng::seed_from_u64(9);
    let mut untouched = StdRng::seed_from_u64(9);
    assert_eq!(
        unstable::run_sequence(
            &model,
            &config,
            SequenceInputs {
                observations: &observations,
                actions: &actions,
                rewards: &Tensor::<3>::zeros([1, steps, 1], &device),
                continues: &continues,
                mask: &short_mask,
            },
            1,
            || rng.random::<f32>(),
            &device,
        )
        .err(),
        Some(ModelError::Shape {
            field: "mask",
            expected: vec![1, steps],
            actual: vec![1, steps - 1],
        })
    );
    assert_eq!(rng.next_u64(), untouched.next_u64());
}

/// Deterministic, distinct values in roughly `[-0.9, 0.9]`.
fn ramp(len: usize, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|index| (index as f32 * 0.37 + offset).sin() * 0.9)
        .collect()
}

#[test]
fn run_sequence_draws_once_per_row_and_group_and_overshoot_draws_nothing() {
    let device = Device::flex();
    let mut config = DynamicsConfig::default();
    config.hidden = 6;
    config.groups = 3;
    config.classes = 4;
    config.feature = 5;
    config.unimix = 0.1;
    config.reward_bins = 5;
    // `Dynamics::new` draws from Flex's global RNG; the seed fixes the parameters behind the
    // inequality assertions below.
    let _rng = FlexRngGuard::lock();
    device.seed(31);
    let model = Dynamics::new(&config, &device).unwrap();
    let (batch, steps) = (2, 3);
    let observations = Tensor::<3>::from_data(
        TensorData::new(
            ramp(batch * steps * config.obs_dim, 0.1),
            [batch, steps, config.obs_dim],
        ),
        &device,
    );
    let actions = Tensor::<3>::from_data(
        TensorData::new(
            (0..batch * steps)
                .flat_map(|row| {
                    let mut one_hot = vec![0.0; config.n_actions];
                    one_hot[row % config.n_actions] = 1.0;
                    one_hot
                })
                .collect::<Vec<f32>>(),
            [batch, steps, config.n_actions],
        ),
        &device,
    );
    let rewards = Tensor::<3>::from_data(
        TensorData::new(ramp(batch * steps, 0.7), [batch, steps, 1]),
        &device,
    );
    let continues = Tensor::<3>::from_data(
        TensorData::new(vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0], [batch, steps, 1]),
        &device,
    );
    let mask = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0], [batch, steps]),
        &device,
    );
    let run_on = |asynchronous: bool, seed: u64, warmup: usize| {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut draws = 0usize;
        let inputs = SequenceInputs {
            observations: &observations,
            actions: &actions,
            rewards: &rewards,
            continues: &continues,
            mask: &mask,
        };
        let uniform = || {
            draws += 1;
            rng.random::<f32>()
        };
        let losses: SeqLosses = if asynchronous {
            let mut future = std::pin::pin!(unstable::run_sequence_async(
                &model, &config, inputs, warmup, uniform, &device,
            ));
            let Poll::Ready(losses) = future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            else {
                panic!("Flex completes the asynchronous sequence reads on the first poll");
            };
            losses
        } else {
            unstable::run_sequence(&model, &config, inputs, warmup, uniform, &device)
        }
        .unwrap();
        let terms = [
            losses.recon,
            losses.reward,
            losses.kl,
            losses.open_loop,
            losses.continue_loss,
        ]
        .map(|term| {
            let value = values(term)[0];
            assert!(value.is_finite());
            value.to_bits()
        });
        (draws, terms)
    };
    let run = |seed: u64, warmup: usize| run_on(false, seed, warmup);
    // The asynchronous entry point returns the same losses, bit for bit, from the same draws.
    for warmup in [1, steps] {
        assert_eq!(run_on(true, 3, warmup), run(3, warmup));
    }

    // One draw per batch row and latent group at every teacher-forced step, masked rows included.
    let (draws, overshoot) = run(3, 1);
    assert_eq!(draws, batch * steps * config.groups);
    assert_eq!(run(3, 1), (draws, overshoot));
    // The overshoot pass draws nothing and leaves the teacher-forced terms alone; with warmup
    // covering every step it predicts nothing.
    let (draws_without, without) = run(3, steps);
    assert_eq!(draws_without, draws);
    assert_eq!(
        [without[0], without[1], without[2], without[4]],
        [overshoot[0], overshoot[1], overshoot[2], overshoot[4]]
    );
    assert_eq!(without[3], 0.0f32.to_bits());
    assert_ne!(overshoot[3], 0.0f32.to_bits());
    // The draws choose the posterior samples the decoder reconstructs from.
    assert_ne!(run(4, 1).1[0], overshoot[0]);
}

#[test]
fn model_horizon_error_scores_each_horizon_against_its_own_step() {
    let device = Device::flex();
    let mut config = DynamicsConfig::default();
    config.hidden = 6;
    config.groups = 2;
    config.classes = 3;
    config.feature = 5;
    // `Dynamics::new` draws from Flex's global RNG; the seed fixes the parameters behind the
    // inequality assertions below.
    let _rng = FlexRngGuard::lock();
    device.seed(37);
    let model = Dynamics::new(&config, &device).unwrap();
    let (warmup, horizon, steps) = (2, 2, 4);
    let observed = ramp(steps * config.obs_dim, 0.3);
    let observations = |values: Vec<f32>| {
        Tensor::<3>::from_data(TensorData::new(values, [1, steps, config.obs_dim]), &device)
    };
    let actions = Tensor::<3>::from_data(
        TensorData::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [1, steps, config.n_actions],
        ),
        &device,
    );
    let curves = |values: Vec<f32>| {
        unstable::model_horizon_error(
            &model,
            &config,
            &observations(values),
            &actions,
            warmup,
            horizon,
            &device,
        )
        .unwrap()
    };

    let (rolled, frozen) = curves(observed.clone());
    assert_eq!((rolled.len(), frozen.len()), (horizon, horizon));
    assert!(
        rolled
            .iter()
            .chain(&frozen)
            .all(|error| error.is_finite() && *error >= 0.0)
    );
    assert_eq!(curves(observed.clone()), (rolled.clone(), frozen.clone()));

    // Horizon k scores step warmup + k and never feeds it back: moving the last step's
    // observation changes only the last horizon of both curves.
    let mut moved = observed;
    let last = (steps - 1) * config.obs_dim;
    moved[last..].iter_mut().for_each(|value| *value += 0.5);
    let (moved_rolled, moved_frozen) = curves(moved);
    assert_eq!(
        (moved_rolled[0].to_bits(), moved_frozen[0].to_bits()),
        (rolled[0].to_bits(), frozen[0].to_bits())
    );
    assert_ne!(moved_rolled[1].to_bits(), rolled[1].to_bits());
    assert_ne!(moved_frozen[1].to_bits(), frozen[1].to_bits());
}

#[test]
fn raw_dynamics_preserves_error_order_and_mixed_encoder_validation() {
    let device = Device::flex();
    let mut config = DynamicsConfig::default();
    config.groups = usize::MAX;
    config.classes = 1;
    config.n_actions = 1;
    config.obs_dim = 1;
    config.pixel = Some((1, 1, 1));
    config.mixed = Some(vec![world_model::config::ObservationPart::State { dim: 1 }]);
    config.reward_bins = 2;
    config.reward_symlog_range = 0.0;
    assert_eq!(
        Dynamics::new(&config, &device).err(),
        Some(ConfigError::DimensionOverflow {
            field: "GRU input width"
        })
    );

    config.groups = 1;
    assert_eq!(
        Dynamics::new(&config, &device).err(),
        Some(ConfigError::Invalid {
            field: "mixed",
            reason: "cannot be combined with pixel"
        })
    );

    config.pixel = None;
    assert_eq!(
        Dynamics::new(&config, &device).err(),
        Some(ConfigError::Invalid {
            field: "reward_symlog_range",
            reason: "reward two-hot grid must be representable"
        })
    );
}

#[test]
fn mixed_encoder_parts_are_the_declared_branches_in_order() {
    // The compatibility constructor draws from Flex's global RNG.
    let _rng = FlexRngGuard::lock();
    let device = Device::flex();
    let mixed = MixedEncoder::try_new_compat(
        &[
            MixedComponentDescriptor::Pixels {
                offset: 0,
                channels: 1,
                height: 4,
                width: 4,
            },
            MixedComponentDescriptor::State { offset: 16, dim: 3 },
        ],
        19,
        4,
        2,
        &device,
    )
    .unwrap();
    assert!(matches!(
        mixed.parts.as_slice(),
        [
            MixedPart::Pixels(MixedPixelsPart {
                offset: 0,
                len: 16,
                ..
            }),
            MixedPart::State(MixedStatePart {
                offset: 16,
                dim: 3,
                ..
            }),
        ]
    ));

    // The fused feature is the fuse layer over the branch features in declaration order.
    let observation = Tensor::<2>::from_data(TensorData::new(ramp(2 * 19, 0.4), [2, 19]), &device);
    let branches = mixed
        .parts
        .iter()
        .map(|part| match part {
            MixedPart::Pixels(part) => part.conv.forward_flat(
                observation
                    .clone()
                    .slice([0..2, part.offset..part.offset + part.len]),
            ),
            MixedPart::State(part) => part.mlp.forward(
                observation
                    .clone()
                    .slice([0..2, part.offset..part.offset + part.dim]),
            ),
        })
        .collect();
    assert_eq!(
        common::bits(mixed.forward(observation)),
        common::bits(mixed.fuse.forward(Tensor::cat(branches, 1)))
    );
}

#[test]
fn async_straight_through_sampler_matches_the_synchronous_one() {
    let device = Device::flex();
    let logits = Tensor::<3>::from_data(TensorData::new(ramp(2 * 3 * 4, 0.2), [2, 3, 4]), &device);
    let sample = |seed: u64| {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut draws = 0usize;
        let result = {
            let mut future = std::pin::pin!(unstable::straight_through_unimix_async(
                logits.clone(),
                || {
                    draws += 1;
                    rng.random::<f32>()
                },
                &device,
                0.1,
            ));
            let Poll::Ready(result) = future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            else {
                panic!("the asynchronous sampler awaits nothing");
            };
            result
        };
        (draws, result)
    };
    let (draws, sampled) = sample(5);
    assert_eq!(draws, 2 * 3);
    let mut rng = StdRng::seed_from_u64(5);
    let synchronous =
        unstable::straight_through_unimix(logits.clone(), || rng.random::<f32>(), &device, 0.1)
            .unwrap();
    assert_eq!(common::bits(sampled.unwrap()), common::bits(synchronous));

    let classless = Tensor::<3>::zeros([1, 2, 0], &device);
    let mut future = std::pin::pin!(unstable::straight_through_unimix_async(
        classless,
        || unreachable!("no draw without classes"),
        &device,
        0.0,
    ));
    let Poll::Ready(result) = future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    else {
        panic!("the asynchronous sampler awaits nothing");
    };
    assert!(result.is_err());
}

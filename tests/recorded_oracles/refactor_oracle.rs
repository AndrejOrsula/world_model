//! Reference output recorded on Flex before the performance refactors: keyed
//! initialization,
//! transition and legacy-batch losses and gradients, sampled forecasts under both
//! noise modes, the compatibility sequence helpers and fitter steps. Batch sizes
//! include one, where Flex's matmul takes a different kernel than for wider batches, so a refactor
//! that changes a layer's row count from one to more is caught here. Every forward value kept its
//! bits through 4.1-4.4. The gradient and fitted-parameter digests were re-recorded after 4.1,
//! which reassociates the encoder's weight-gradient reduction;
//! `flattened_encoding_matches_per_step_encoding_within_reassociation` pins the earlier digests
//! and bounds the difference.

use std::num::NonZeroUsize;
use std::vec::IntoIter;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
#[cfg(feature = "training")]
use burn::tensor::Gradients;
use burn::tensor::{Device, Tensor, TensorData};
use world_model::config::Field::Set;
use world_model::data::{
    BatchShape, TransitionBatchInput, TransitionDataInput, TransitionMetadata,
    ValidatedTransitionBatch,
};
#[cfg(feature = "training")]
use world_model::dynamics::Fitter;
#[cfg(feature = "training")]
use world_model::dynamics::Recipe;
use world_model::dynamics::{
    ConfigInput, Init, Model, Noise, NoiseKey, Objective, ResolvedConfig, StreamId,
};
use world_model::unstable::{Dynamics, DynamicsConfig, SequenceInputs};

use crate::common::FlexRngGuard;
use crate::golden;

fn fnv(hash: &mut u64, words: impl IntoIterator<Item = u32>) {
    for word in words {
        for byte in word.to_le_bytes() {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn digest<const D: usize>(tensor: Tensor<D>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    fnv(&mut hash, golden::bits(tensor));
    hash
}

/// Digests every float parameter's values in module visiting order.
struct ValueDigest(u64);

impl ModuleVisitor for ValueDigest {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        fnv(&mut self.0, golden::bits(param.val()));
    }
}

fn module_digest<M: Module>(module: &M) -> u64 {
    let mut visitor = ValueDigest(0xcbf2_9ce4_8422_2325);
    module.visit(&mut visitor);
    visitor.0
}

/// Digests every float parameter's gradient in module visiting order; a parameter without one
/// contributes `u32::MAX`.
#[cfg(feature = "training")]
struct GradDigest<'a> {
    grads: &'a Gradients,
    hash: u64,
}

#[cfg(feature = "training")]
impl ModuleVisitor for GradDigest<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        match param.val().grad(self.grads) {
            Some(grad) => fnv(&mut self.hash, golden::bits(grad)),
            None => fnv(&mut self.hash, [u32::MAX]),
        }
    }
}

#[cfg(feature = "training")]
fn gradient_digest<M: Module>(module: &M, grads: &Gradients) -> u64 {
    let mut visitor = GradDigest {
        grads,
        hash: 0xcbf2_9ce4_8422_2325,
    };
    module.visit(&mut visitor);
    visitor.hash
}

fn ramp(len: usize, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|index| (index as f32 * 0.37 + offset).sin() * 0.9)
        .collect()
}

/// The reference configurations, each with the `unstable::DynamicsConfig` its sequence-helper rows
/// take: the same values over `DynamicsConfig::default()`, which supplies the resolution defaults.
fn configs() -> Vec<(&'static str, ResolvedConfig, DynamicsConfig)> {
    let mut vector = ConfigInput::default();
    vector.hidden = Set(6);
    vector.groups = Set(3);
    vector.classes = Set(4);
    vector.feature = Set(5);
    vector.unimix = Set(0.1);
    let mut vector_raw = DynamicsConfig::default();
    vector_raw.hidden = 6;
    vector_raw.groups = 3;
    vector_raw.classes = 4;
    vector_raw.feature = 5;
    vector_raw.unimix = 0.1;
    let mut pixel = ConfigInput::default();
    pixel.hidden = Set(6);
    pixel.groups = Set(2);
    pixel.classes = Set(3);
    pixel.feature = Set(5);
    pixel.obs_dim = Set(4);
    pixel.pixel = Set(Some((1, 2, 2)));
    let mut pixel_raw = DynamicsConfig::default();
    pixel_raw.hidden = 6;
    pixel_raw.groups = 2;
    pixel_raw.classes = 3;
    pixel_raw.feature = 5;
    pixel_raw.obs_dim = 4;
    pixel_raw.pixel = Some((1, 2, 2));
    vec![
        (
            "vector",
            ConfigInput::resolve_layers(&[vector]).unwrap(),
            vector_raw,
        ),
        (
            "pixel",
            ConfigInput::resolve_layers(&[pixel]).unwrap(),
            pixel_raw,
        ),
    ]
}

/// The model's parameters in an unstable [`Dynamics`], for the sequence helpers that take one.
///
/// `Model` keeps its `Dynamics` private and is its only module field, so a compatibility-built
/// `Dynamics` of the same configuration takes the model's parameter values in module visiting
/// order. Building it draws from Flex's global RNG; every compatibility row below reseeds first.
fn unstable_dynamics(model: &Model, config: &DynamicsConfig, device: &Device) -> Dynamics {
    struct Collect(Vec<TensorData>);
    impl ModuleVisitor for Collect {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.push(param.val().into_data());
        }
    }
    struct Replace<'a> {
        values: IntoIter<TensorData>,
        device: &'a Device,
    }
    impl ModuleMapper for Replace<'_> {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let data = self
                .values
                .next()
                .expect("the model has a value for every parameter");
            assert_eq!(
                *data.shape(),
                param.val().shape(),
                "parameter shapes differ"
            );
            let device = self.device;
            param.map(|_| Tensor::from_data(data, device))
        }
    }
    let mut collect = Collect(Vec::new());
    model.visit(&mut collect);
    let mut replace = Replace {
        values: collect.0.into_iter(),
        device,
    };
    let dynamics = Dynamics::new(config, device).unwrap().map(&mut replace);
    assert!(
        replace.values.next().is_none(),
        "the model has more parameters"
    );
    dynamics
}

fn one_hot_actions(rows: usize, width: usize) -> Vec<f32> {
    let mut actions = vec![0.0; rows * width];
    for row in 0..rows {
        actions[row * width + row % width] = 1.0;
    }
    actions
}

/// A transition batch with one invalid tail row per lane after the first and a reset before the
/// second step of the last lane.
fn transition_batch(
    config: &ResolvedConfig,
    lanes: usize,
    steps: usize,
) -> ValidatedTransitionBatch {
    let rows = lanes * steps;
    let valid = (0..rows)
        .map(|row| !(row % steps == steps - 1 && row / steps > 0 && steps > 1))
        .collect::<Vec<_>>();
    let reset = (0..rows)
        .map(|row| steps > 1 && row / steps == lanes - 1 && row % steps == 1 && valid[row])
        .collect::<Vec<_>>();
    ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(lanes, steps, config.obs_dim(), config.action_dim()),
        ramp(rows * config.obs_dim(), 0.1 + lanes as f32),
        one_hot_actions(rows, config.action_dim()),
        valid,
        Some(config.action_schema().clone()),
        None,
        None,
        None,
        None,
        TransitionMetadata::new(
            Some(vec![false; rows]),
            Some(vec![false; rows]),
            Some(reset),
            None,
        ),
    ))
    .unwrap()
}

fn keyed_model(config: &ResolvedConfig, device: &Device, key: u64) -> Model {
    config
        .build_model_with_init(device, Init::Keyed(NoiseKey::new(key)))
        .unwrap()
}

fn record_horizon_errors(
    out: &mut String,
    name: &str,
    lanes: usize,
    rolled: &[f32],
    frozen: &[f32],
) {
    let label = format!("{name} B={lanes} horizon");
    let values = rolled
        .iter()
        .chain(frozen)
        .map(|value| format!("{:08x}", value.to_bits()))
        .collect::<Vec<_>>()
        .join(" ");
    if lanes != 2 {
        out.push_str(&format!("{label} {values}\n"));
        return;
    }

    println!("{label} {values}");
    let expected = match name {
        "vector" => [0x3e98_ba07, 0x3ef3_2530, 0x3e94_f614, 0x3ef5_b36b],
        "pixel" => [0x3e85_b461, 0x3efa_8cfc, 0x3e88_9fce, 0x3ef8_9c2b],
        _ => panic!("no batched horizon golden for {name}"),
    };
    assert_eq!(
        (rolled.len(), frozen.len()),
        (2, 2),
        "{name} horizon lengths"
    );

    // The x86 SIMD mean sums its lanes in pairs. These scalar reference values are positive.
    let max_ulps = u32::from(cfg!(all(target_arch = "x86_64", feature = "simd")));
    for (index, (value, reference)) in rolled.iter().chain(frozen).zip(expected).enumerate() {
        let bits = value.to_bits();
        assert!(
            bits.abs_diff(reference) <= max_ulps,
            "{label}[{index}] got {bits:08x}, expected {reference:08x} within {max_ulps} ULP"
        );
    }
    out.push_str(&format!("{label}\n"));
}

/// The recorded comparison report for `device`; with an autodiff device it also digests gradients.
fn report(device: &Device) -> String {
    let mut out = String::new();
    let objective = Objective::default();
    for (name, config, raw) in configs() {
        let model = keyed_model(&config, device, 501);
        out.push_str(&format!("{name} init={:016x}\n", module_digest(&model)));
        for (lanes, steps) in [(1, 1), (1, 3), (2, 3), (3, 2)] {
            let noise = Noise::Keyed {
                key: NoiseKey::new(503),
                stream: StreamId::new((lanes * 10 + steps) as u64),
            };
            let batch = transition_batch(&config, lanes, steps);
            let transitions = model.losses_transitions(&batch, &objective, noise).unwrap();
            let rows = lanes * steps;
            let legacy = config
                .validate_batch(TransitionBatchInput::new(
                    BatchShape::new(lanes, steps, config.obs_dim(), config.action_dim()),
                    ramp(rows * config.obs_dim(), 0.2 + lanes as f32),
                    one_hot_actions(rows, config.action_dim()),
                    ramp(rows, 1.3),
                    vec![1.0; rows],
                    (0..rows)
                        .map(|row| if row % steps == 1 { 0.0 } else { 1.0 })
                        .collect(),
                ))
                .unwrap();
            let legacy = model.losses(&legacy, &objective, noise).unwrap();
            for (kind, losses) in [("transitions", transitions), ("legacy", legacy)] {
                out.push_str(&format!(
                    "{name} B={lanes} T={steps} {kind} recon={:08x} kl={:08x}",
                    golden::bits(losses.reconstruction.clone())[0],
                    golden::bits(losses.kl.clone())[0]
                ));
                // Only a training build has autodiff devices.
                #[cfg(feature = "training")]
                if device.is_autodiff() {
                    let grads = (losses.reconstruction + losses.kl).backward();
                    out.push_str(&format!(" grads={:016x}", gradient_digest(&model, &grads)));
                }
                out.push('\n');
            }
        }
        if device.is_autodiff() {
            continue;
        }
        let mut legacy_config = raw;
        legacy_config.free_bits = objective.free_bits();
        legacy_config.kl_balance = objective.kl_balance();
        legacy_config.kl_scale = objective.kl_scale();
        let dynamics = unstable_dynamics(&model, &legacy_config, device);
        for lanes in [1, 2] {
            let steps = 3;
            let rows = lanes * steps;
            let sequence = |values: Vec<f32>, width: usize| {
                Tensor::<3>::from_data(TensorData::new(values, [lanes, steps, width]), device)
            };
            let observations = sequence(ramp(rows * config.obs_dim(), 0.6), config.obs_dim());
            let actions = sequence(
                one_hot_actions(rows, config.action_dim()),
                config.action_dim(),
            );
            let mask =
                Tensor::<2>::from_data(TensorData::new(vec![1.0; rows], [lanes, steps]), device);
            let mut draw = 0u32;
            let (rewards, continues) = (sequence(ramp(rows, 0.9), 1), sequence(vec![1.0; rows], 1));
            let losses = world_model::unstable::run_sequence(
                &dynamics,
                &legacy_config,
                SequenceInputs {
                    observations: &observations,
                    actions: &actions,
                    rewards: &rewards,
                    continues: &continues,
                    mask: &mask,
                },
                1,
                || {
                    draw += 1;
                    (draw as f32 * 0.618_034).fract()
                },
                device,
            )
            .unwrap();
            let terms = [
                losses.recon,
                losses.reward,
                losses.kl,
                losses.open_loop,
                losses.continue_loss,
            ]
            .map(|term| format!("{:08x}", golden::bits(term)[0]));
            out.push_str(&format!(
                "{name} B={lanes} run_sequence {} draws={draw}\n",
                terms.join(" ")
            ));
            let (rolled, frozen) = world_model::unstable::model_horizon_error(
                &dynamics,
                &legacy_config,
                &observations,
                &actions,
                1,
                2,
                device,
            )
            .unwrap();
            record_horizon_errors(&mut out, name, lanes, &rolled, &frozen);
        }
        for (lanes, particles) in [(1, 1), (1, 3), (2, 1), (2, 3)] {
            let horizon = 3;
            let carry = model
                .initial_carry(NonZeroUsize::new(lanes).unwrap())
                .unwrap();
            let observation = Tensor::<2>::from_data(
                TensorData::new(
                    ramp(lanes * config.obs_dim(), 0.4),
                    [lanes, config.obs_dim()],
                ),
                device,
            );
            let actions = Tensor::<3>::from_data(
                TensorData::new(
                    one_hot_actions(lanes * horizon, config.action_dim()),
                    [lanes, horizon, config.action_dim()],
                ),
                device,
            );
            let particles = NonZeroUsize::new(particles).unwrap();
            let keyed = Noise::Keyed {
                key: NoiseKey::new(507),
                stream: StreamId::new(lanes as u64),
            };
            let posterior = model.observe(&carry, observation.clone(), keyed).unwrap();
            let sampled = model
                .forecast_sampled(&posterior, actions.clone(), particles, keyed)
                .unwrap();
            out.push_str(&format!(
                "{name} B={lanes} P={particles} keyed obs={:016x} latents={:016x}\n",
                digest(sampled.future_observations),
                digest(sampled.future_latents)
            ));
            device.seed(509);
            let posterior = model.observe(&carry, observation, Noise::Compat).unwrap();
            let sampled = model
                .forecast_sampled(&posterior, actions, particles, Noise::Compat)
                .unwrap();
            out.push_str(&format!(
                "{name} B={lanes} P={particles} compat obs={:016x} latents={:016x}\n",
                digest(sampled.future_observations),
                digest(sampled.future_latents)
            ));
        }
    }
    out
}

#[test]
#[cfg_attr(
    all(target_arch = "aarch64", any(feature = "simd", feature = "rayon")),
    ignore = "recorded goldens pin scalar Flex kernels; aarch64 SIMD rounds differently"
)]
fn inference_paths_match_the_recorded_oracle() {
    // The compatibility rows reseed Flex's global RNG and digest the draws that follow.
    let _rng = FlexRngGuard::lock();
    let report = report(&Device::flex());
    println!("{report}");
    golden::assert_report(
        "refactor inference paths",
        &report,
        &[
            (
                "x86_64-fma",
                "\
                 vector init=883f844d9af775f7\n\
                 vector B=1 T=1 transitions recon=3f2c56e0 kl=3dccccce\n\
                 vector B=1 T=1 legacy recon=3ee065cd kl=3dccccce\n\
                 vector B=1 T=3 transitions recon=3f00c413 kl=3dccccce\n\
                 vector B=1 T=3 legacy recon=3f385f90 kl=3dccccce\n\
                 vector B=2 T=3 transitions recon=3ed270a5 kl=3dcccccf\n\
                 vector B=2 T=3 legacy recon=3eca25ec kl=3dccccce\n\
                 vector B=3 T=2 transitions recon=3ec0a6d4 kl=3dccccce\n\
                 vector B=3 T=2 legacy recon=3e8d59c0 kl=3dccccce\n\
                 vector B=1 run_sequence 3eee31da 3f7ee532 3dccccce 3ec50672 3f563937 draws=9\n\
                 vector B=1 horizon 3e133d96 3f20370c 3e0ef393 3f251a89\n\
                 vector B=2 run_sequence 3ee1fcee 3f55b3e2 3dccccce 3ec5ef9b 3f5a8f08 draws=18\n\
                 vector B=2 horizon\n\
                 vector B=1 P=1 keyed obs=8bc5139bbe9f6b79 latents=fa583015d16d3a08\n\
                 vector B=1 P=1 compat obs=9cd2cab2e5ea9e6c latents=27ab54e4f92cfac8\n\
                 vector B=1 P=3 keyed obs=6e02c656f50c7612 latents=0ecb978cf1f70dc8\n\
                 vector B=1 P=3 compat obs=697650cfbe156fb2 latents=d961af9cd0344b98\n\
                 vector B=2 P=1 keyed obs=8121d745d5979bf0 latents=a1489800bb85a435\n\
                 vector B=2 P=1 compat obs=a0e7ee99a36b65dd latents=797453ba108b8745\n\
                 vector B=2 P=3 keyed obs=3c25d4ad8e269466 latents=cd5d4e0eb1667385\n\
                 vector B=2 P=3 compat obs=0f9c4c7a52859f8d latents=7fa65dc2c56aa1b5\n\
                 pixel init=7e59679f11078609\n\
                 pixel B=1 T=1 transitions recon=3f065fa1 kl=3dccccce\n\
                 pixel B=1 T=1 legacy recon=3ef01684 kl=3dccccce\n\
                 pixel B=1 T=3 transitions recon=3f178d1c kl=3dccccce\n\
                 pixel B=1 T=3 legacy recon=3f590b94 kl=3dccccce\n\
                 pixel B=2 T=3 transitions recon=3ed2fd62 kl=3dcccccf\n\
                 pixel B=2 T=3 legacy recon=3ee57214 kl=3dccccce\n\
                 pixel B=3 T=2 transitions recon=3ed944f6 kl=3dccccce\n\
                 pixel B=3 T=2 legacy recon=3e932d53 kl=3dccccce\n\
                 pixel B=1 run_sequence 3ed0c0da 3f996a3b 3dccccce 3ed3513b 3f67560a draws=6\n\
                 pixel B=1 horizon 3de31898 3f36ee28 3df069cd 3f30f50c\n\
                 pixel B=2 run_sequence 3edbcd44 3f6004e0 3dccccce 3ec020af 3f647068 draws=12\n\
                 pixel B=2 horizon\n\
                 pixel B=1 P=1 keyed obs=ac255b5f0a3046c9 latents=3c7aa856a382a1a5\n\
                 pixel B=1 P=1 compat obs=88c02232e291bb2f latents=325e0f1bb813bb95\n\
                 pixel B=1 P=3 keyed obs=61332f646df533ce latents=565199579c5d6e65\n\
                 pixel B=1 P=3 compat obs=e43f2f16f36471df latents=c29b43f6a023fc45\n\
                 pixel B=2 P=1 keyed obs=67f696b0b984f0b7 latents=bbdb9ab7ac4c5525\n\
                 pixel B=2 P=1 compat obs=26e1c39a46d2ddae latents=7e5300f69c975625\n\
                 pixel B=2 P=3 keyed obs=a7feb2483b31e204 latents=8e01fcb82e7538b5\n\
                 pixel B=2 P=3 compat obs=3a81e7a0b1944c77 latents=a528004df61a3f75\n",
            ),
            (
                "aarch64-neon",
                "\
                 vector init=883f844d9af775f7\n\
                 vector B=1 T=1 transitions recon=3f2c56e0 kl=3dccccce\n\
                 vector B=1 T=1 legacy recon=3ee065cc kl=3dccccce\n\
                 vector B=1 T=3 transitions recon=3f00c412 kl=3dccccce\n\
                 vector B=1 T=3 legacy recon=3f385f90 kl=3dccccce\n\
                 vector B=2 T=3 transitions recon=3ed270a5 kl=3dcccccf\n\
                 vector B=2 T=3 legacy recon=3eca25ec kl=3dccccce\n\
                 vector B=3 T=2 transitions recon=3ec0a6d4 kl=3dccccce\n\
                 vector B=3 T=2 legacy recon=3e8d59c0 kl=3dccccce\n\
                 vector B=1 run_sequence 3eee31da 3f7ee533 3dccccce 3ec50672 3f563937 draws=9\n\
                 vector B=1 horizon 3e133d96 3f20370c 3e0ef393 3f251a89\n\
                 vector B=2 run_sequence 3ee1fcee 3f55b3e2 3dccccce 3ec5ef9b 3f5a8f08 draws=18\n\
                 vector B=2 horizon\n\
                 vector B=1 P=1 keyed obs=c27d53f0cddc930a latents=fa583015d16d3a08\n\
                 vector B=1 P=1 compat obs=15b7a0971c8060a5 latents=27ab54e4f92cfac8\n\
                 vector B=1 P=3 keyed obs=6e02c656f50c7612 latents=0ecb978cf1f70dc8\n\
                 vector B=1 P=3 compat obs=697650cfbe156fb2 latents=d961af9cd0344b98\n\
                 vector B=2 P=1 keyed obs=8121d745d5979bf0 latents=a1489800bb85a435\n\
                 vector B=2 P=1 compat obs=a0e7ee99a36b65dd latents=797453ba108b8745\n\
                 vector B=2 P=3 keyed obs=3c25d4ad8e269466 latents=cd5d4e0eb1667385\n\
                 vector B=2 P=3 compat obs=0f9c4c7a52859f8d latents=7fa65dc2c56aa1b5\n\
                 pixel init=7e59679f11078609\n\
                 pixel B=1 T=1 transitions recon=3f065fa1 kl=3dccccce\n\
                 pixel B=1 T=1 legacy recon=3ef01684 kl=3dccccce\n\
                 pixel B=1 T=3 transitions recon=3f178d1c kl=3dccccce\n\
                 pixel B=1 T=3 legacy recon=3f590b94 kl=3dccccce\n\
                 pixel B=2 T=3 transitions recon=3ed2fd62 kl=3dcccccf\n\
                 pixel B=2 T=3 legacy recon=3ee57214 kl=3dccccce\n\
                 pixel B=3 T=2 transitions recon=3ed944f6 kl=3dccccce\n\
                 pixel B=3 T=2 legacy recon=3e932d53 kl=3dccccce\n\
                 pixel B=1 run_sequence 3ed0c0da 3f996a3c 3dccccce 3ed3513b 3f67560a draws=6\n\
                 pixel B=1 horizon 3de31897 3f36ee28 3df069cd 3f30f50c\n\
                 pixel B=2 run_sequence 3edbcd44 3f6004e0 3dccccce 3ec020af 3f647068 draws=12\n\
                 pixel B=2 horizon\n\
                 pixel B=1 P=1 keyed obs=7cd4dc73328e7a06 latents=3c7aa856a382a1a5\n\
                 pixel B=1 P=1 compat obs=42e99a5996e0d67e latents=325e0f1bb813bb95\n\
                 pixel B=1 P=3 keyed obs=61332f646df533ce latents=565199579c5d6e65\n\
                 pixel B=1 P=3 compat obs=e43f2f16f36471df latents=c29b43f6a023fc45\n\
                 pixel B=2 P=1 keyed obs=67f696b0b984f0b7 latents=bbdb9ab7ac4c5525\n\
                 pixel B=2 P=1 compat obs=26e1c39a46d2ddae latents=7e5300f69c975625\n\
                 pixel B=2 P=3 keyed obs=a7feb2483b31e204 latents=8e01fcb82e7538b5\n\
                 pixel B=2 P=3 compat obs=3a81e7a0b1944c77 latents=a528004df61a3f75\n",
            ),
        ],
    );
}

#[cfg(feature = "training")]
#[test]
#[cfg_attr(
    all(target_arch = "aarch64", any(feature = "simd", feature = "rayon")),
    ignore = "recorded goldens pin scalar Flex kernels; aarch64 SIMD rounds differently"
)]
fn gradients_and_fitter_steps_match_the_recorded_oracle() {
    let device = Device::flex().autodiff();
    let mut report = report(&device);
    for (name, config, _) in configs() {
        let mut fitter = Fitter::new_with_init(
            config.clone(),
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(513)),
        )
        .unwrap();
        let batches = [
            transition_batch(&config, 2, 3),
            transition_batch(&config, 1, 3),
        ];
        for step in 0..4u64 {
            let outcome = fitter
                .step(
                    &batches[(step % 2) as usize],
                    Noise::Keyed {
                        key: NoiseKey::new(515),
                        stream: StreamId::new(step),
                    },
                )
                .unwrap();
            report.push_str(&format!(
                "{name} fit step={step} recon={:08x} kl={:08x}\n",
                golden::bits(outcome.losses.reconstruction)[0],
                golden::bits(outcome.losses.kl)[0]
            ));
        }
        let params = module_digest(fitter.model());
        report.push_str(&format!("{name} fit params={params:016x}\n"));
        // The same steps over batches uploaded once end at the same parameters.
        let mut prepared_fitter = Fitter::new_with_init(
            config.clone(),
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(513)),
        )
        .unwrap();
        let prepared = batches
            .each_ref()
            .map(|batch| prepared_fitter.model().prepare_transitions(batch).unwrap());
        for step in 0..4u64 {
            drop(
                prepared_fitter
                    .step_prepared(
                        &prepared[(step % 2) as usize],
                        Noise::Keyed {
                            key: NoiseKey::new(515),
                            stream: StreamId::new(step),
                        },
                    )
                    .unwrap(),
            );
        }
        assert_eq!(module_digest(prepared_fitter.model()), params);
    }
    println!("{report}");
    golden::assert_report(
        "refactor gradients and fitter steps",
        &report,
        &[
            (
                "x86_64-fma",
                "\
                 vector init=883f844d9af775f7\n\
                 vector B=1 T=1 transitions recon=3f2c56e0 kl=3dccccce grads=54cf84dafcfa40d4\n\
                 vector B=1 T=1 legacy recon=3ee065cd kl=3dccccce grads=af72d299fbf15796\n\
                 vector B=1 T=3 transitions recon=3f00c413 kl=3dccccce grads=f60dff1238074db7\n\
                 vector B=1 T=3 legacy recon=3f385f90 kl=3dccccce grads=9b87fbaf88e03bda\n\
                 vector B=2 T=3 transitions recon=3ed270a5 kl=3dcccccf grads=b3a08d30191fb1dc\n\
                 vector B=2 T=3 legacy recon=3eca25ec kl=3dccccce grads=f237ba45ca350eb5\n\
                 vector B=3 T=2 transitions recon=3ec0a6d4 kl=3dccccce grads=26ef938c6372cc02\n\
                 vector B=3 T=2 legacy recon=3e8d59c0 kl=3dccccce grads=6057dfaf3a733e77\n\
                 pixel init=7e59679f11078609\n\
                 pixel B=1 T=1 transitions recon=3f065fa1 kl=3dccccce grads=0a17206310b60a86\n\
                 pixel B=1 T=1 legacy recon=3ef01684 kl=3dccccce grads=0131131c886a375d\n\
                 pixel B=1 T=3 transitions recon=3f178d1c kl=3dccccce grads=fdadb271392848b7\n\
                 pixel B=1 T=3 legacy recon=3f590b94 kl=3dccccce grads=33605c57da2111c6\n\
                 pixel B=2 T=3 transitions recon=3ed2fd62 kl=3dcccccf grads=9213d01b8382e7ff\n\
                 pixel B=2 T=3 legacy recon=3ee57214 kl=3dccccce grads=b7890f3d0d385f1f\n\
                 pixel B=3 T=2 transitions recon=3ed944f6 kl=3dccccce grads=e2f3730bef9974d8\n\
                 pixel B=3 T=2 legacy recon=3e932d53 kl=3dccccce grads=3dd711290ef10700\n\
                 vector fit step=0 recon=3f00eb8b kl=3dccddea\n\
                 vector fit step=1 recon=3f1ddfd6 kl=3dccccce\n\
                 vector fit step=2 recon=3f0205e1 kl=3dd26fcd\n\
                 vector fit step=3 recon=3f2f80fc kl=3dccccce\n\
                 vector fit params=d0fd7ad7c1f37ff1\n\
                 pixel fit step=0 recon=3eedfb68 kl=3dfc4df8\n\
                 pixel fit step=1 recon=3f25f520 kl=3de84466\n\
                 pixel fit step=2 recon=3f073782 kl=3df3054d\n\
                 pixel fit step=3 recon=3f263be6 kl=3deaa7db\n\
                 pixel fit params=1bf0290ad67079e5\n",
            ),
            (
                "aarch64-neon",
                "\
                 vector init=883f844d9af775f7\n\
                 vector B=1 T=1 transitions recon=3f2c56e0 kl=3dccccce grads=8c9b9f8aa7fca29e\n\
                 vector B=1 T=1 legacy recon=3ee065cc kl=3dccccce grads=8de453a3b6dad961\n\
                 vector B=1 T=3 transitions recon=3f00c412 kl=3dccccce grads=13424d49fd28354c\n\
                 vector B=1 T=3 legacy recon=3f385f90 kl=3dccccce grads=e72ebd4366f63a68\n\
                 vector B=2 T=3 transitions recon=3ed270a5 kl=3dcccccf grads=7c56700397866423\n\
                 vector B=2 T=3 legacy recon=3eca25ec kl=3dccccce grads=9b2ffe605911fb6b\n\
                 vector B=3 T=2 transitions recon=3ec0a6d4 kl=3dccccce grads=debaf78762e31d76\n\
                 vector B=3 T=2 legacy recon=3e8d59c0 kl=3dccccce grads=d476276211b9e0bd\n\
                 pixel init=7e59679f11078609\n\
                 pixel B=1 T=1 transitions recon=3f065fa1 kl=3dccccce grads=ccbd83175899c47b\n\
                 pixel B=1 T=1 legacy recon=3ef01684 kl=3dccccce grads=1af41f68f862340b\n\
                 pixel B=1 T=3 transitions recon=3f178d1c kl=3dccccce grads=28ec82dab35c3d1e\n\
                 pixel B=1 T=3 legacy recon=3f590b94 kl=3dccccce grads=8c86c0b67c08b206\n\
                 pixel B=2 T=3 transitions recon=3ed2fd62 kl=3dcccccf grads=f1c895d2541fb843\n\
                 pixel B=2 T=3 legacy recon=3ee57214 kl=3dccccce grads=17808f4a8750e139\n\
                 pixel B=3 T=2 transitions recon=3ed944f6 kl=3dccccce grads=f1c5a4ffa7986aa0\n\
                 pixel B=3 T=2 legacy recon=3e932d53 kl=3dccccce grads=7e88a2dcef8bc7d9\n\
                 vector fit step=0 recon=3f00eb8b kl=3dccddea\n\
                 vector fit step=1 recon=3f1ddfd6 kl=3dccccce\n\
                 vector fit step=2 recon=3f0205e1 kl=3dd26fcd\n\
                 vector fit step=3 recon=3f2f80fc kl=3dccccce\n\
                 vector fit params=42fd7d9d0c4aa1b6\n\
                 pixel fit step=0 recon=3eedfb68 kl=3dfc4df8\n\
                 pixel fit step=1 recon=3f25f521 kl=3de84466\n\
                 pixel fit step=2 recon=3f073782 kl=3df3054d\n\
                 pixel fit step=3 recon=3f263be6 kl=3deaa7db\n\
                 pixel fit params=90aab441e0ccdf38\n",
            ),
        ],
    );
}

/// Every float parameter's gradient values, in module visiting order.
#[cfg(feature = "training")]
struct GradValues<'a> {
    grads: &'a Gradients,
    values: Vec<Vec<f32>>,
}

#[cfg(feature = "training")]
impl ModuleVisitor for GradValues<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.values.push(
            param
                .val()
                .grad(self.grads)
                .map(|grad| grad.into_data().try_to_vec::<f32>().unwrap())
                .unwrap_or_default(),
        );
    }
}

/// The sequence loss encodes a whole sequence in one encoder pass. The forward values keep their
/// bits; the encoder's weight gradient becomes one `B * T`-row reduction instead of `T` per-step
/// reductions summed by autodiff, so gradient bits move within float reassociation error. Per-step
/// encoding passed as attached features reproduces the earlier per-step graph exactly.
#[cfg(feature = "training")]
#[test]
#[cfg_attr(
    all(target_arch = "aarch64", any(feature = "simd", feature = "rayon")),
    ignore = "recorded goldens pin scalar Flex kernels; aarch64 SIMD rounds differently"
)]
fn flattened_encoding_matches_per_step_encoding_within_reassociation() {
    let device = Device::flex().autodiff();
    let objective = Objective::default();
    let mut worst = 0.0f32;
    let mut digests = String::new();
    for (name, config, _) in configs() {
        let model = keyed_model(&config, &device, 501);
        for (lanes, steps) in [(1, 3), (2, 3), (3, 2)] {
            let rows = lanes * steps;
            let batch = config
                .validate_batch(TransitionBatchInput::new(
                    BatchShape::new(lanes, steps, config.obs_dim(), config.action_dim()),
                    ramp(rows * config.obs_dim(), 0.2 + lanes as f32),
                    one_hot_actions(rows, config.action_dim()),
                    ramp(rows, 1.3),
                    vec![1.0; rows],
                    (0..rows)
                        .map(|row| if row % steps == 1 { 0.0 } else { 1.0 })
                        .collect(),
                ))
                .unwrap();
            let observations = Tensor::<3>::from_data(
                TensorData::new(
                    batch.observations().to_vec(),
                    [lanes, steps, config.obs_dim()],
                ),
                &device,
            );
            let per_step = Tensor::cat(
                (0..steps)
                    .map(|step| {
                        model
                            .encode(
                                observations
                                    .clone()
                                    .slice([0..lanes, step..step + 1, 0..config.obs_dim()])
                                    .squeeze_dim::<2>(1),
                            )
                            .unwrap()
                            .reshape([lanes, 1, config.feature_dim()])
                    })
                    .collect(),
                1,
            );
            let noise = Noise::Keyed {
                key: NoiseKey::new(503),
                stream: StreamId::new((lanes * 10 + steps) as u64),
            };
            let runs = [
                model.losses(&batch, &objective, noise).unwrap(),
                model
                    .losses_with_features(&batch, per_step, &objective, noise)
                    .unwrap(),
            ]
            .map(|losses| {
                let terms = (
                    golden::bits(losses.reconstruction.clone()),
                    golden::bits(losses.kl.clone()),
                );
                let grads = (losses.reconstruction + losses.kl).backward();
                let mut visitor = GradValues {
                    grads: &grads,
                    values: Vec::new(),
                };
                model.visit(&mut visitor);
                (terms, visitor.values, gradient_digest(&model, &grads))
            });
            let [
                (flat_terms, flat_grads, _),
                (step_terms, step_grads, step_digest),
            ] = runs;
            assert_eq!(flat_terms, step_terms);
            digests.push_str(&format!(
                "{name} lanes={lanes} steps={steps} grads={step_digest:016x}\n"
            ));
            assert_eq!(flat_grads.len(), step_grads.len());
            for (flat, step) in flat_grads.iter().zip(&step_grads) {
                assert_eq!(flat.len(), step.len());
                let scale = step.iter().fold(0.0f32, |max, value| max.max(value.abs()));
                for (a, b) in flat.iter().zip(step) {
                    worst = worst.max((a - b).abs() / scale.max(f32::MIN_POSITIVE));
                }
            }
        }
    }
    println!("{digests}");
    println!("worst gradient difference relative to its tensor's largest entry: {worst:e}");
    // Per-step encoding reproduces the legacy-batch gradient digests `report` recorded before
    // single-pass encoding.
    golden::assert_report(
        "per-step encoding gradients",
        &digests,
        &[
            (
                "x86_64-fma",
                "\
                 vector lanes=1 steps=3 grads=c5c440295067d4d7\n\
                 vector lanes=2 steps=3 grads=ef4fd2bcd7921976\n\
                 vector lanes=3 steps=2 grads=6057dfaf3a733e77\n\
                 pixel lanes=1 steps=3 grads=8003f59a39b4206d\n\
                 pixel lanes=2 steps=3 grads=593067414270072a\n\
                 pixel lanes=3 steps=2 grads=3dd711290ef10700\n",
            ),
            (
                "aarch64-neon",
                "\
                 vector lanes=1 steps=3 grads=86c289fc78a1822f\n\
                 vector lanes=2 steps=3 grads=aa3fe768db3f6898\n\
                 vector lanes=3 steps=2 grads=d476276211b9e0bd\n\
                 pixel lanes=1 steps=3 grads=5cd5e860f58aceb5\n\
                 pixel lanes=2 steps=3 grads=869b3f7d373044fc\n\
                 pixel lanes=3 steps=2 grads=7e88a2dcef8bc7d9\n",
            ),
        ],
    );
    assert!(worst <= 8.0 * f32::EPSILON, "{worst:e}");
}

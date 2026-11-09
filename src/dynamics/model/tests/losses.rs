use super::*;

/// The public sequence objective preserves the raw-tensor oracle's terms and every parameter
/// gradient bit-for-bit for the same model, objective, window and keyed noise stream.
#[cfg(feature = "training")]
#[test]
fn sequence_objective_matches_raw_sequence_terms_and_parameter_gradients() {
    use crate::data::TransitionBatchInput;
    use crate::dynamics::noise::UniformSource;
    use burn::module::{Module, ModuleVisitor, Param};

    struct GradBits<'a> {
        gradients: &'a burn::tensor::Gradients,
        values: Vec<Vec<u32>>,
    }
    impl ModuleVisitor for GradBits<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.values.push(
                param
                    .val()
                    .grad(self.gradients)
                    .map(bits)
                    .unwrap_or_default(),
            );
        }
    }
    fn total(
        reconstruction: Tensor<1>,
        reward: Tensor<1>,
        kl: Tensor<1>,
        open_loop: Tensor<1>,
        continuation: Tensor<1>,
    ) -> Tensor<1> {
        reconstruction + reward + kl + open_loop + continuation
    }
    fn evaluate(
        model: &Model,
        reconstruction: Tensor<1>,
        reward: Tensor<1>,
        kl: Tensor<1>,
        open_loop: Tensor<1>,
        continuation: Tensor<1>,
    ) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let terms = [
            bits(reconstruction.clone()),
            bits(reward.clone()),
            bits(kl.clone()),
            bits(open_loop.clone()),
            bits(continuation.clone()),
        ];
        let gradients = total(reconstruction, reward, kl, open_loop, continuation).backward();
        let mut visited = GradBits {
            gradients: &gradients,
            values: Vec::new(),
        };
        model.inner().visit(&mut visited);
        (terms.to_vec(), visited.values)
    }

    let device = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(6),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(5),
        ..Default::default()
    }])
    .unwrap();
    let model = config
        .build_model_with_init(
            &device,
            Init::Keyed(crate::dynamics::noise::NoiseKey::new(81)),
        )
        .unwrap();
    let batch = config
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, 3, 4, 2),
            (0..12).map(|index| (index as f32 * 0.31).sin()).collect(),
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            vec![0.2, -0.7, 1.3],
            vec![1.0, 1.0, 0.0],
            vec![1.0; 3],
        ))
        .unwrap();
    let objective = Objective::default();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(82),
        stream: crate::dynamics::noise::StreamId::new(4),
    };
    let stable = model
        .sequence_objective_losses(&batch, &objective, 1, noise)
        .unwrap();
    let stable_result = evaluate(
        &model,
        stable.reconstruction,
        stable.reward,
        stable.kl,
        stable.open_loop,
        stable.continuation,
    );

    let n = batch.batch_size();
    let t = batch.steps();
    let observations = Tensor::from_data(
        TensorData::new(batch.observations().to_vec(), [n, t, 4]),
        &device,
    );
    let actions = Tensor::from_data(
        TensorData::new(batch.actions().to_vec(), [n, t, 2]),
        &device,
    );
    let rewards = Tensor::from_data(
        TensorData::new(batch.rewards().to_vec(), [n, t, 1]),
        &device,
    );
    let continues = Tensor::from_data(
        TensorData::new(batch.continues().to_vec(), [n, t, 1]),
        &device,
    );
    let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
    let mut source = crate::dynamics::noise::sequence_rng(noise);
    let raw = crate::dynamics::sequence_objective::run_sequence(
        model.inner(),
        &config.legacy(&objective),
        crate::dynamics::sequence_objective::SequenceInputs {
            observations: &observations,
            actions: &actions,
            rewards: &rewards,
            continues: &continues,
            mask: &mask,
        },
        1,
        || source.uniform_f32(),
        &device,
    )
    .unwrap();
    let raw_result = evaluate(
        &model,
        raw.recon,
        raw.reward,
        raw.kl,
        raw.open_loop,
        raw.continue_loss,
    );
    assert!(stable_result.1.iter().any(|gradient| !gradient.is_empty()));
    assert_eq!(stable_result, raw_result);
}

/// Fixed-input oracle for the public legacy-batch losses: `losses` and `losses_with_features` on
/// a keyed model under `Noise::Keyed`, at `T = 1` and at `T = 2` with a masked tail, pinning
/// the reconstruction and KL bits and, with `training`, every parameter and input gradient.
/// Recorded before the trimmed teacher-forced core replaced the two-pass legacy route.
fn legacy_batch_oracle(device: &Device) -> String {
    use crate::data::TransitionBatchInput;
    #[cfg(feature = "training")]
    fn fnv(hash: &mut u64, words: Vec<u32>) {
        for word in words {
            for byte in word.to_le_bytes() {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(6),
        groups: crate::config::Field::Set(3),
        classes: crate::config::Field::Set(4),
        feature: crate::config::Field::Set(5),
        unimix: crate::config::Field::Set(0.1),
        ..Default::default()
    }])
    .expect("oracle configuration is valid");
    let model = config
        .build_model_with_init(
            device,
            Init::Keyed(crate::dynamics::noise::NoiseKey::new(311)),
        )
        .expect("oracle model construction succeeds");
    let objective = Objective::default();
    let mut report = String::new();
    for (steps, mask) in [(1, vec![1.0, 1.0]), (2, vec![1.0, 1.0, 1.0, 0.0])] {
        let rows = 2 * steps;
        let ramp = |len: usize, offset: f32| {
            (0..len)
                .map(|index| (index as f32 * 0.37 + offset).sin() * 0.9)
                .collect::<Vec<f32>>()
        };
        let mut actions = vec![0.0; rows * 2];
        for row in 0..rows {
            actions[row * 2 + row % 2] = 1.0;
        }
        let batch = config
            .validate_batch(TransitionBatchInput::new(
                BatchShape::new(2, steps, 4, 2),
                ramp(rows * 4, 0.1),
                actions,
                ramp(rows, 1.3),
                vec![1.0; rows],
                mask,
            ))
            .expect("oracle batch is valid");
        let noise = Noise::Keyed {
            key: crate::dynamics::noise::NoiseKey::new(29),
            stream: crate::dynamics::noise::StreamId::new(steps as u64),
        };
        let features = Tensor::<3>::from_data(
            TensorData::new(
                ramp(rows * config.feature_dim(), 0.7),
                [2, steps, config.feature_dim()],
            ),
            device,
        );
        let features = if device.is_autodiff() {
            features.require_grad()
        } else {
            features
        };
        for (name, losses) in [
            (
                "losses",
                model
                    .losses(&batch, &objective, noise)
                    .expect("oracle loss succeeds"),
            ),
            (
                "losses_with_features",
                model
                    .losses_with_features(&batch, features.clone(), &objective, noise)
                    .expect("oracle feature loss succeeds"),
            ),
        ] {
            report.push_str(&format!(
                "T={steps} {name} recon={:08x} kl={:08x}",
                tensor_bits(losses.reconstruction.clone())[0],
                tensor_bits(losses.kl.clone())[0]
            ));
            #[cfg(feature = "training")]
            if device.is_autodiff() {
                use burn::module::{Module, ModuleVisitor, Param};
                struct Digest<'a> {
                    grads: &'a burn::tensor::Gradients,
                    hash: u64,
                }
                impl ModuleVisitor for Digest<'_> {
                    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                        match param.val().grad(self.grads) {
                            Some(grad) => fnv(&mut self.hash, tensor_bits(grad)),
                            None => fnv(&mut self.hash, vec![u32::MAX]),
                        }
                    }
                }
                let grads = (losses.reconstruction + losses.kl).backward();
                let mut digest = Digest {
                    grads: &grads,
                    hash: 0xcbf2_9ce4_8422_2325,
                };
                model.inner().visit(&mut digest);
                if name == "losses_with_features" {
                    fnv(
                        &mut digest.hash,
                        tensor_bits(
                            features
                                .grad(&grads)
                                .expect("features require gradients on autodiff device"),
                        ),
                    );
                }
                report.push_str(&format!(" grads={:016x}", digest.hash));
            }
            report.push('\n');
        }
    }
    report
}

#[test]
fn losses_and_attached_features_match_for_padded_multi_lane_batches() {
    use crate::data::{TransitionBatchInput, ValidatedBatch};

    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let model = keyed_model(&config, &device, 431);
    let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
        BatchShape::new(3, 4, 4, 2),
        (0..48).map(|i| i as f32 / 20.0).collect(),
        (0..24).map(|i| (i % 2) as f32).collect(),
        (0..12).map(|i| i as f32 / 10.0).collect(),
        vec![1.0; 12],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ))
    .unwrap();
    let features = model
        .encode_sequence_values(&model.upload_observations(&batch, &device))
        .unwrap();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(431),
        stream: crate::dynamics::noise::StreamId::new(17),
    };
    let direct = model.losses(&batch, &Objective::default(), noise).unwrap();
    let attached = model
        .losses_with_features(&batch, features, &Objective::default(), noise)
        .unwrap();
    assert_eq!(bits(direct.reconstruction), bits(attached.reconstruction));
    assert_eq!(bits(direct.kl), bits(attached.kl));
}

#[test]
fn public_losses_match_compat_sequence_with_resolved_objective_bits() {
    use crate::data::TransitionBatchInput;
    use crate::dynamics::noise::UniformSource;

    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let model = keyed_model(&config, &device, 27);
    let batch = config
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, 2, 4, 2),
            vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.1],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ))
        .unwrap();
    let objective = Objective::default();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(27),
        stream: crate::dynamics::noise::StreamId::new(8),
    };
    let actual = model.losses(&batch, &objective, noise).unwrap();
    let n = batch.batch_size();
    let t = batch.steps();
    let observations = Tensor::from_data(
        TensorData::new(batch.observations().to_vec(), [n, t, 4]),
        &device,
    );
    let actions = Tensor::from_data(
        TensorData::new(batch.actions().to_vec(), [n, t, 2]),
        &device,
    );
    let rewards = Tensor::from_data(
        TensorData::new(batch.rewards().to_vec(), [n, t, 1]),
        &device,
    );
    let continues = Tensor::from_data(
        TensorData::new(batch.continues().to_vec(), [n, t, 1]),
        &device,
    );
    let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
    let legacy_config = config.legacy(&objective);
    let mut source = crate::dynamics::noise::sequence_rng(noise);
    let expected = crate::dynamics::sequence_objective::run_sequence(
        model.inner(),
        &legacy_config,
        crate::dynamics::sequence_objective::SequenceInputs {
            observations: &observations,
            actions: &actions,
            rewards: &rewards,
            continues: &continues,
            mask: &mask,
        },
        t,
        || source.uniform_f32(),
        &device,
    )
    .unwrap();
    assert_eq!(
        tensor_bits(actual.reconstruction.clone()),
        tensor_bits(expected.recon)
    );
    assert_eq!(tensor_bits(actual.kl.clone()), tensor_bits(expected.kl));

    let identity = model.shape.config_digest;
    let changed_objective = Objective::new(100.0, 0.8, 1.7).unwrap();
    let changed = model.losses(&batch, &changed_objective, noise).unwrap();
    assert_ne!(tensor_bits(actual.kl), tensor_bits(changed.kl));
    assert_eq!(model.shape.config_digest, identity);
    assert_eq!(config.legacy(&changed_objective).kl_scale, 1.7);
}

#[test]
fn keyed_losses_use_the_23_bit_transform_instead_of_rand_conversion() {
    use crate::data::TransitionBatchInput;
    use crate::dynamics::noise::UniformSource;
    use rand::RngExt;

    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(8),
        classes: crate::config::Field::Set(64),
        feature: crate::config::Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let model = keyed_model(&config, &device, 23);
    let batch = config
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, 2, 4, 2),
            vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.1],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ))
        .unwrap();
    let objective = Objective::default();
    let legacy_config = config.legacy(&objective);

    // Find a keyed draw pair that lands on opposite sides of a posterior
    // sampling boundary. This keeps the assertion about sampled latents,
    // rather than differences in float encodings alone.
    let first_observation = Tensor::from_data(
        TensorData::new(batch.observations()[..4].to_vec(), [1, 4]),
        &device,
    );
    let feature = model.inner().encoder.forward(first_observation);
    let posterior_logits = model
        .inner()
        .posterior
        .forward(Tensor::cat(
            vec![Tensor::zeros([1, config.hidden()], &device), feature],
            1,
        ))
        .reshape([1, legacy_config.groups, legacy_config.classes]);
    let probabilities =
        crate::distributions::soft_latent_unimix(posterior_logits, legacy_config.unimix)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
    let mut noise = None;
    'search: for seed in 0..1_000_000 {
        let candidate = Noise::Keyed {
            key: crate::dynamics::noise::NoiseKey::new(seed),
            stream: crate::dynamics::noise::StreamId::new(8),
        };
        let mut keyed = crate::dynamics::noise::sequence_rng(candidate);
        let mut rand_converted = crate::dynamics::noise::sequence_rng(candidate);
        for group in 0..legacy_config.groups {
            let keyed_draw = keyed.uniform_f32();
            let rand_draw = rand_converted.random::<f32>();
            if keyed_draw == rand_draw {
                continue;
            }
            let mut cumulative = 0.0;
            for class in 0..legacy_config.classes {
                cumulative += probabilities[group * legacy_config.classes + class];
                if (keyed_draw < cumulative) != (rand_draw < cumulative) {
                    noise = Some(candidate);
                    break 'search;
                }
            }
        }
    }
    let noise = noise.expect("key search should cross a posterior sampling boundary");
    let actual = model.losses(&batch, &objective, noise).unwrap();
    let n = batch.batch_size();
    let t = batch.steps();
    let observations = Tensor::from_data(
        TensorData::new(batch.observations().to_vec(), [n, t, 4]),
        &device,
    );
    let actions = Tensor::from_data(
        TensorData::new(batch.actions().to_vec(), [n, t, 2]),
        &device,
    );
    let rewards = Tensor::from_data(
        TensorData::new(batch.rewards().to_vec(), [n, t, 1]),
        &device,
    );
    let continues = Tensor::from_data(
        TensorData::new(batch.continues().to_vec(), [n, t, 1]),
        &device,
    );
    let mask = Tensor::from_data(TensorData::new(batch.mask().to_vec(), [n, t]), &device);
    let mut keyed_rng = crate::dynamics::noise::sequence_rng(noise);
    let rand_converted = crate::dynamics::sequence_objective::run_sequence(
        model.inner(),
        &legacy_config,
        crate::dynamics::sequence_objective::SequenceInputs {
            observations: &observations,
            actions: &actions,
            rewards: &rewards,
            continues: &continues,
            mask: &mask,
        },
        t,
        || keyed_rng.random::<f32>(),
        &device,
    )
    .unwrap();

    assert!(
        tensor_bits(actual.reconstruction) != tensor_bits(rand_converted.recon)
            || tensor_bits(actual.kl) != tensor_bits(rand_converted.kl),
        "keyed losses must differ from Rand's conversion of the same keyed words"
    );
}

#[test]
fn changing_objective_does_not_invalidate_a_carry() {
    use crate::data::TransitionBatchInput;

    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        ..Default::default()
    }])
    .unwrap();
    let model = keyed_model(&config, &device, 61);
    let carry = model.initial_carry(NonZeroUsize::new(1).unwrap()).unwrap();
    let batch = config
        .validate_batch(TransitionBatchInput::new(
            BatchShape::new(1, 1, 4, 2),
            vec![0.1, 0.2, 0.3, 0.4],
            vec![1.0, 0.0],
            vec![0.0],
            vec![1.0],
            vec![1.0],
        ))
        .unwrap();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(27),
        stream: crate::dynamics::noise::StreamId::new(8),
    };

    let _ = model.losses(&batch, &Objective::default(), noise).unwrap();
    let _ = model
        .losses(&batch, &Objective::new(1.0, 0.5, 1.5).unwrap(), noise)
        .unwrap();

    let posterior = model
        .observe(
            &carry,
            Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
            noise,
        )
        .unwrap();
    let next = model
        .advance(
            &posterior,
            Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 2]), &device),
        )
        .unwrap();
    assert_eq!(next.revision(), model.revision());
}

/// `losses` uploads the observations once, encodes them in one pass and reuses the
/// upload as reconstruction targets; on an autodiff device it equals the public attached-feature
/// path over the same flattened encoding in loss and in every parameter gradient, bit for bit.
#[cfg(feature = "training")]
#[test]
fn losses_equal_attached_flattened_features_in_value_and_gradient() {
    use crate::data::{TransitionBatchInput, ValidatedBatch};
    use burn::module::{Module, ModuleVisitor, Param};

    struct Grads<'a> {
        grads: &'a burn::tensor::Gradients,
        bits: Vec<Vec<u32>>,
    }
    impl ModuleVisitor for Grads<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.bits
                .push(param.val().grad(self.grads).map(bits).unwrap_or_default());
        }
    }

    let device = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(8),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(8),
        unimix: crate::config::Field::Set(0.1),
        ..Default::default()
    }])
    .unwrap();
    let model = config
        .build_model_with_init(
            &device,
            Init::Keyed(crate::dynamics::noise::NoiseKey::new(73)),
        )
        .unwrap();
    let batch = ValidatedBatch::try_from(TransitionBatchInput::new(
        BatchShape::new(3, 4, 4, 2),
        (0..48).map(|i| (i as f32 * 0.37).sin()).collect(),
        (0..24).map(|i| (i % 2) as f32).collect(),
        (0..12).map(|i| i as f32 / 10.0).collect(),
        vec![1.0; 12],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    ))
    .unwrap();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(74),
        stream: crate::dynamics::noise::StreamId::new(5),
    };
    let run = |losses: DynamicsLosses| {
        let values = (bits(losses.reconstruction.clone()), bits(losses.kl.clone()));
        let grads = (losses.reconstruction + losses.kl).backward();
        let mut visitor = Grads {
            grads: &grads,
            bits: Vec::new(),
        };
        model.inner().visit(&mut visitor);
        (values, visitor.bits)
    };
    let direct = run(model.losses(&batch, &Objective::default(), noise).unwrap());
    let features = model
        .encode_sequence_values(&model.upload_observations(&batch, &device))
        .unwrap();
    let attached = run(model
        .losses_with_features(&batch, features, &Objective::default(), noise)
        .unwrap());
    assert!(direct.1.iter().any(|grad| !grad.is_empty()));
    assert_eq!(direct, attached);
}

/// Legacy masks only weight the loss terms: unlike transition batches, which must be right
/// padded and zero their invalid inputs, a legacy batch may mask a middle step, and that
/// step still draws its latent and advances the recurrence into the next valid step.
#[test]
fn legacy_masked_middle_step_still_feeds_the_recurrence() {
    use crate::data::TransitionBatchInput;
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[ConfigInput {
        hidden: crate::config::Field::Set(6),
        groups: crate::config::Field::Set(2),
        classes: crate::config::Field::Set(3),
        feature: crate::config::Field::Set(5),
        ..Default::default()
    }])
    .unwrap();
    let model = config
        .build_model_with_init(
            &device,
            Init::Keyed(crate::dynamics::noise::NoiseKey::new(41)),
        )
        .unwrap();
    let noise = Noise::Keyed {
        key: crate::dynamics::noise::NoiseKey::new(42),
        stream: crate::dynamics::noise::StreamId::new(1),
    };
    let losses = |delta: &[f32], mask: [f32; 3]| {
        let batch = config
            .validate_batch(TransitionBatchInput::new(
                BatchShape::new(1, 3, 4, 2),
                (0..12).map(|index| (index as f32 * 0.37).sin()).collect(),
                vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                vec![0.0; 3],
                vec![1.0; 3],
                mask.to_vec(),
            ))
            .unwrap();
        // The middle step's features move by `delta`; the others stay fixed.
        let features = (0..15)
            .map(|index| {
                (index as f32 * 0.29).cos()
                    + if index / 5 == 1 {
                        delta[index % 5]
                    } else {
                        0.0
                    }
            })
            .collect::<Vec<f32>>();
        let features = Tensor::from_data(TensorData::new(features, [1, 3, 5]), &device);
        let losses = model
            .losses_with_features(&batch, features, &Objective::default(), noise)
            .unwrap();
        (
            tensor_bits(losses.reconstruction)[0],
            tensor_bits(losses.kl)[0],
        )
    };
    // Opposite moves of the masked middle step's features select different latents there,
    // which reach the last step only through the recurrence and change its terms.
    let (up, down) = ([30.0; 5], [-30.0; 5]);
    assert_ne!(losses(&up, [1.0, 0.0, 1.0]), losses(&down, [1.0, 0.0, 1.0]));
    // With the last step masked too, nothing downstream is scored and the moves change nothing.
    let first_only = losses(&[0.0; 5], [1.0, 0.0, 0.0]);
    assert_eq!(losses(&up, [1.0, 0.0, 0.0]), first_only);
    assert_eq!(losses(&down, [1.0, 0.0, 0.0]), first_only);
}

#[test]
fn legacy_batch_losses_match_the_recorded_oracle() {
    let report = legacy_batch_oracle(&Device::flex());
    println!("{report}");
    crate::internal::golden::assert_report(
        "legacy batch losses",
        &report,
        &[
            (
                "x86_64-fma",
                "\
                     T=1 losses recon=3ea51b03 kl=3dccccce\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f3\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a7\n",
            ),
            (
                "aarch64-neon",
                "\
                     T=1 losses recon=3ea51b03 kl=3dccccce\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f3\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a7\n",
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
fn legacy_batch_gradients_match_the_recorded_oracle() {
    let report = legacy_batch_oracle(&Device::flex().autodiff());
    println!("{report}");
    // The T=2 `losses` digest was re-recorded for single-pass encoding: its one flattened encoder
    // pass reassociates the encoder weight gradient while the losses keep their bits; the
    // attached-features rows, encoded outside the loss, are unchanged.
    crate::internal::golden::assert_report(
        "legacy batch gradients",
        &report,
        &[
            (
                "x86_64-fma",
                "\
                     T=1 losses recon=3ea51b03 kl=3dccccce grads=9a4de38622b0a58d\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce grads=beb96e01d2c07a54\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f2 grads=9bf49bbe4a6abe6d\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a8 grads=a3128b8131332696\n",
            ),
            (
                "aarch64-neon",
                "\
                     T=1 losses recon=3ea51b03 kl=3dccccce grads=16e972540ac80e25\n\
                     T=1 losses_with_features recon=3ea13c83 kl=3dccccce grads=ad06778d1bfe2717\n\
                     T=2 losses recon=3ea8fc1a kl=3dd630f2 grads=a41614d3882e2180\n\
                     T=2 losses_with_features recon=3ea8fc1a kl=3dce64a8 grads=36a1fa1745f737e1\n",
            ),
        ],
    );
}

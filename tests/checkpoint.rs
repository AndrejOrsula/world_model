#![cfg(all(feature = "checkpoint", feature = "flex"))]

mod common;

use burn::tensor::{Device, Tensor, TensorData};
use world_model::config::{Field, ObservationPart};
use world_model::dynamics::ConfigInput;
use world_model::dynamics::Init;
use world_model::dynamics::Model;
use world_model::dynamics::Noise;
use world_model::dynamics::NoiseKey;
use world_model::dynamics::ResolvedConfig;
use world_model::dynamics::StreamId;
use world_model::error::SnapshotError;
use world_model::snapshot::Checkpoint;
use world_model::snapshot::SnapshotLimits;

/// A model with keyed initialization, which leaves Flex's global RNG alone. Loading a checkpoint
/// still draws from it (the load builds a compatibility-initialized model first), but no
/// assertion in this binary depends on those draws.
fn keyed_model(config: &ResolvedConfig, device: &Device) -> Model {
    config
        .build_model_with_init(device, Init::Keyed(NoiseKey::new(13)))
        .expect("a resolved configuration should build a keyed model")
}

fn action_free_config() -> ResolvedConfig {
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.obs_dim = Field::Set(4);
    layer.n_actions = Field::Set(0);
    ConfigInput::resolve_layers(&[layer]).expect("action-free config should resolve")
}

#[test]
fn action_free_checkpoint_roundtrips_exactly_and_forecasts_zero_width_actions() {
    let device = Device::flex();
    let config = action_free_config();
    assert_eq!(config.action_dim(), 0);
    let model = keyed_model(&config, &device);
    let checkpoint = model.save_checkpoint().unwrap();
    let restored = Model::load_checkpoint_trusted(&config, &device, checkpoint.clone()).unwrap();
    let resaved = restored.save_checkpoint().unwrap();
    assert_eq!(checkpoint.weights(), resaved.weights());
    assert_eq!(checkpoint.manifest_json(), resaved.manifest_json());
    assert_eq!(model.revision(), restored.revision());
    let mut controlled = ConfigInput::default();
    controlled.hidden = Field::Set(8);
    controlled.groups = Field::Set(2);
    controlled.classes = Field::Set(3);
    controlled.feature = Field::Set(8);
    controlled.obs_dim = Field::Set(4);
    controlled.n_actions = Field::Set(1);
    let controlled = ConfigInput::resolve_layers(&[controlled]).unwrap();
    assert!(Model::load_checkpoint_trusted(&controlled, &device, checkpoint.clone()).is_err());
    let controlled_checkpoint = keyed_model(&controlled, &device).save_checkpoint().unwrap();
    assert!(Model::load_checkpoint_trusted(&config, &device, controlled_checkpoint).is_err());

    let observation =
        Tensor::from_data(TensorData::new(vec![0.1, -0.2, 0.3, 0.4], [1, 4]), &device);
    let noise = Noise::Keyed {
        key: NoiseKey::new(0xacf1),
        stream: StreamId::new(4),
    };
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let posterior = model.observe(&carry, observation.clone(), noise).unwrap();
    let restored_posterior = restored
        .observe(
            &restored
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            observation,
            noise,
        )
        .unwrap();
    let actions = Tensor::from_data(TensorData::new(Vec::<f32>::new(), [1, 3, 0]), &device);
    let mean = model
        .forecast_mean_field(&posterior, actions.clone())
        .unwrap();
    let restored_mean = restored
        .forecast_mean_field(&restored_posterior, actions.clone())
        .unwrap();
    assert_eq!(
        common::bits(mean.future_observations),
        common::bits(restored_mean.future_observations)
    );
    assert_eq!(
        common::bits(mean.future_latents),
        common::bits(restored_mean.future_latents)
    );
    let sampled = model
        .forecast_sampled(
            &posterior,
            actions.clone(),
            std::num::NonZeroUsize::new(2).unwrap(),
            noise,
        )
        .unwrap();
    let restored_sampled = restored
        .forecast_sampled(
            &restored_posterior,
            actions,
            std::num::NonZeroUsize::new(2).unwrap(),
            noise,
        )
        .unwrap();
    assert_eq!(
        common::bits(sampled.future_observations),
        common::bits(restored_sampled.future_observations)
    );
    assert_eq!(
        common::bits(sampled.future_latents),
        common::bits(restored_sampled.future_latents)
    );
}

#[test]
fn safetensors_checkpoint_roundtrips_weights_revision_and_forecast() {
    let device = Device::flex();
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();
    let model = keyed_model(&config, &device);
    let checkpoint = model.save_checkpoint().unwrap();
    let saved_carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let restored = Model::load_checkpoint(&config, &device, checkpoint.clone()).unwrap();
    assert_ne!(model.revision(), restored.revision());
    assert!(matches!(
        restored.observe(
            &saved_carry,
            Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
            Noise::Keyed {
                key: NoiseKey::new(21),
                stream: StreamId::new(5)
            },
        ),
        Err(world_model::error::ModelError::StaleCarry)
    ));
    let trusted = Model::load_checkpoint_trusted(&config, &device, checkpoint).unwrap();
    assert_eq!(model.revision(), trusted.revision());
    assert!(
        trusted
            .observe(
                &saved_carry,
                Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device),
                Noise::Keyed {
                    key: NoiseKey::new(21),
                    stream: StreamId::new(5)
                },
            )
            .is_ok()
    );
    let obs = Tensor::from_data(TensorData::new(vec![0.1, 0.2, 0.3, 0.4], [1, 4]), &device);
    let carry = model
        .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
        .unwrap();
    let noise = Noise::Keyed {
        key: NoiseKey::new(21),
        stream: StreamId::new(5),
    };
    let posterior = model.observe(&carry, obs.clone(), noise).unwrap();
    let restored_posterior = restored
        .observe(
            &restored
                .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
                .unwrap(),
            obs,
            noise,
        )
        .unwrap();
    let actions = Tensor::from_data(
        TensorData::new(vec![1.0, 0.0, 0.0, 1.0], [1, 2, 2]),
        &device,
    );
    let a = model
        .forecast_mean_field(&posterior, actions.clone())
        .unwrap();
    let b = restored
        .forecast_mean_field(&restored_posterior, actions)
        .unwrap();
    assert_eq!(
        common::bits(a.future_observations),
        common::bits(b.future_observations)
    );
    assert_eq!(
        common::bits(a.future_latents),
        common::bits(b.future_latents)
    );
}

#[test]
fn mixed_encoder_checkpoint_roundtrips_and_records_its_parts() {
    let device = Device::flex();
    let parts = vec![
        ObservationPart::State { dim: 3 },
        ObservationPart::Pixels {
            channels: 1,
            height: 4,
            width: 6,
        },
        ObservationPart::State { dim: 2 },
    ];
    let mut layer = ConfigInput::default();
    layer.hidden = Field::Set(8);
    layer.groups = Field::Set(2);
    layer.classes = Field::Set(3);
    layer.feature = Field::Set(8);
    layer.obs_dim = Field::Set(29);
    let vector = ConfigInput::resolve_layers(std::slice::from_ref(&layer)).unwrap();
    layer.mixed = Field::Set(Some(parts));
    let config = ConfigInput::resolve_layers(&[layer]).unwrap();

    let model = keyed_model(&config, &device);
    let checkpoint = model.save_checkpoint().unwrap();
    let manifest: serde_json::Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
    assert_eq!(
        manifest["architecture"]["resolved_config"]["mixed"],
        serde_json::json!([
            {"state": {"dim": 3}},
            {"pixels": {"channels": 1, "height": 4, "width": 6}},
            {"state": {"dim": 2}},
        ])
    );
    let vector_checkpoint = keyed_model(&vector, &device).save_checkpoint().unwrap();
    assert!(!vector_checkpoint.manifest_json().contains("mixed"));

    // Public ingestion of the saved parts restores the model bit for bit.
    let parsed = Checkpoint::from_parts(
        checkpoint.manifest_json().to_owned(),
        checkpoint.weights().to_vec(),
    )
    .unwrap();
    let restored = Model::load_checkpoint_trusted(&config, &device, parsed).unwrap();
    let resaved = restored.save_checkpoint().unwrap();
    assert_eq!(checkpoint.weights(), resaved.weights());
    assert_eq!(checkpoint.manifest_json(), resaved.manifest_json());
    let observation = Tensor::from_data(
        TensorData::new((0..29).map(|i| i as f32 / 29.0).collect(), [1, 29]),
        &device,
    );
    let noise = Noise::Keyed {
        key: NoiseKey::new(0x31),
        stream: StreamId::new(2),
    };
    let actions = Tensor::from_data(
        TensorData::new(vec![1.0, 0.0, 0.0, 1.0], [1, 2, 2]),
        &device,
    );
    let forecast = |model: &Model| {
        let carry = model
            .initial_carry(std::num::NonZeroUsize::new(1).unwrap())
            .unwrap();
        let posterior = model.observe(&carry, observation.clone(), noise).unwrap();
        let mean = model
            .forecast_mean_field(&posterior, actions.clone())
            .unwrap();
        (
            common::bits(mean.future_observations),
            common::bits(mean.future_latents),
        )
    };
    assert_eq!(forecast(&model), forecast(&restored));

    // The parts are architecture: a vector or differently packed configuration refuses the
    // snapshot, and a mixed configuration refuses a vector snapshot.
    assert!(matches!(
        Model::load_checkpoint(&vector, &device, checkpoint.clone()),
        Err(SnapshotError::ConfigMismatch)
    ));
    let mut reordered = ConfigInput::default();
    reordered.hidden = Field::Set(8);
    reordered.groups = Field::Set(2);
    reordered.classes = Field::Set(3);
    reordered.feature = Field::Set(8);
    reordered.obs_dim = Field::Set(29);
    reordered.mixed = Field::Set(Some(vec![
        ObservationPart::State { dim: 5 },
        ObservationPart::Pixels {
            channels: 1,
            height: 4,
            width: 6,
        },
    ]));
    let reordered = ConfigInput::resolve_layers(&[reordered]).unwrap();
    assert!(matches!(
        Model::load_checkpoint(&reordered, &device, checkpoint),
        Err(SnapshotError::ConfigMismatch)
    ));
    assert!(matches!(
        Model::load_checkpoint(&config, &device, vector_checkpoint),
        Err(SnapshotError::ConfigMismatch)
    ));
}

#[test]
fn manifest_and_safetensors_are_strictly_validated() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();

    assert!(matches!(
        Checkpoint::from_parts("{\"format_version\":".into(), checkpoint.weights().to_vec()),
        Err(SnapshotError::Json(_) | SnapshotError::JsonPath { .. })
    ));
    let json_source =
        Checkpoint::from_parts("{\"format_version\":".into(), checkpoint.weights().to_vec())
            .unwrap_err();
    assert!(std::error::Error::source(&json_source).is_some());
    let unknown = format!(
        "{},\"unknown\":1}}",
        &checkpoint.manifest_json()[..checkpoint.manifest_json().len() - 1]
    );
    assert!(matches!(
        Checkpoint::from_parts(unknown, checkpoint.weights().to_vec()),
        Err(SnapshotError::Json(_) | SnapshotError::JsonPath { .. })
    ));

    let missing_optional_field = checkpoint.manifest_json().replace(",\"pixel\":null", "");
    assert!(matches!(
        Checkpoint::from_parts(missing_optional_field, checkpoint.weights().to_vec()),
        Err(SnapshotError::Json(_) | SnapshotError::JsonPath { .. })
    ));

    let unsupported = checkpoint
        .manifest_json()
        .replace("\"format_version\":1", "\"format_version\":2");
    assert!(matches!(
        Checkpoint::from_parts(unsupported, checkpoint.weights().to_vec()),
        Err(SnapshotError::Version(2))
    ));

    assert!(matches!(
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), vec![0; 4]),
        Err(SnapshotError::Weights {
            reason: "truncated header length"
        })
    ));
    let safetensors_source =
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), vec![0; 16]).unwrap_err();
    assert!(matches!(&safetensors_source, SnapshotError::SafeTensors(_)));
    assert!(std::error::Error::source(&safetensors_source).is_some());
    let oversized_manifest = " ".repeat(64 * 1024 + 1);
    assert!(matches!(
        Checkpoint::from_parts(oversized_manifest, checkpoint.weights().to_vec()),
        Err(SnapshotError::Limit {
            what: "manifest bytes"
        })
    ));
    let mut oversized_header = vec![0; 8];
    oversized_header[..8].copy_from_slice(&(1024u64 * 1024 + 1).to_le_bytes());
    assert!(matches!(
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), oversized_header),
        Err(SnapshotError::Limit {
            what: "header bytes"
        })
    ));

    let manifest: serde_json::Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
    assert_eq!(manifest["format"], "world_model.inference");
    assert_eq!(manifest["format_version"], 1);
    assert!(manifest["model_revision"].is_string());
    assert_eq!(manifest["architecture"]["family"], "dynamics");
    assert!(manifest["architecture"]["semantic_identity"].is_string());
    assert!(manifest["architecture"]["resolved_config"].is_object());
    assert_eq!(manifest["observation"]["dtype"], "F32");
    assert_eq!(manifest["observation"]["preprocessing"], "identity");
    assert_eq!(manifest["action"]["dtype"], "F32");
    assert_eq!(manifest["action"]["encoding"], "real_vector");
    assert!(
        manifest["weights"]
            .as_array()
            .unwrap()
            .iter()
            .all(|weight| {
                weight["name"].is_string()
                    && weight["shape"].is_array()
                    && weight["dtype"].is_string()
            })
    );
    assert!(manifest["architecture"]["resolved_config"]["action_schema"].is_object());
    assert_eq!(
        manifest["producer"]["package_version"],
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(
        manifest["producer"]["burn_version"],
        world_model::snapshot::BURN_VERSION
    );
    assert!(manifest["producer"]["features"].is_array());
    assert!(manifest["producer"]["backend_device"].is_string());
    let revision = manifest["model_revision"].as_str().unwrap();
    assert_eq!(revision.len(), 32);
    assert!(
        revision
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    );

    let wrong_format = checkpoint
        .manifest_json()
        .replace("world_model.inference", "world_model.other");
    assert!(matches!(
        Checkpoint::from_parts(wrong_format, checkpoint.weights().to_vec()),
        Err(SnapshotError::Manifest { .. })
    ));
    let non_string_revision = checkpoint.manifest_json().replace(
        &format!("\"model_revision\":\"{revision}\""),
        "\"model_revision\":123",
    );
    let revision_error =
        Checkpoint::from_parts(non_string_revision, checkpoint.weights().to_vec()).unwrap_err();
    assert!(matches!(
        revision_error,
        SnapshotError::JsonPath { path, .. } if path.contains("model_revision")
    ));
    let mut changed_action_schema: serde_json::Value =
        serde_json::from_str(checkpoint.manifest_json()).unwrap();
    changed_action_schema["architecture"]["resolved_config"]["action_schema"]["units"][0] =
        "meters".into();
    assert!(matches!(
        Checkpoint::from_parts(
            serde_json::to_string(&changed_action_schema).unwrap(),
            checkpoint.weights().to_vec()
        ),
        Err(SnapshotError::ConfigMismatch | SnapshotError::Manifest { .. })
    ));
    let wrong_dim = checkpoint.manifest_json().replace("\"dim\":4", "\"dim\":5");
    assert!(matches!(
        Checkpoint::from_parts(wrong_dim, checkpoint.weights().to_vec()),
        Err(SnapshotError::ConfigMismatch)
    ));

    let mut duplicate_feature: serde_json::Value =
        serde_json::from_str(checkpoint.manifest_json()).unwrap();
    duplicate_feature["producer"]["features"]
        .as_array_mut()
        .unwrap()
        .push("flex".into());
    duplicate_feature["producer"]["features"]
        .as_array_mut()
        .unwrap()
        .sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    assert!(matches!(
        Checkpoint::from_parts(
            serde_json::to_string(&duplicate_feature).unwrap(),
            checkpoint.weights().to_vec()
        ),
        Err(SnapshotError::Manifest { .. })
    ));

    let mut altered = checkpoint.weights().to_vec();
    *altered.last_mut().unwrap() ^= 1;
    assert!(matches!(
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), altered),
        Err(SnapshotError::Digest)
    ));
    assert!(matches!(
        Checkpoint::from_parts(checkpoint.manifest_json().to_owned(), vec![255; 16]),
        Err(SnapshotError::Limit {
            what: "header bytes"
        })
    ));
    assert!(matches!(
        Model::load_checkpoint_with_limits(
            &config,
            &device,
            checkpoint.clone(),
            SnapshotLimits::default().with_max_weights_bytes(checkpoint.weights().len() - 1),
        ),
        Err(SnapshotError::Limit {
            what: "weights bytes"
        })
    ));
}

/// `Checkpoint::from_parts_with_limits` admits a weight payload of exactly
/// `max_weights_bytes` bytes and refuses the same payload with the limit one byte lower.
#[test]
fn checkpoint_ingress_admits_exactly_its_weight_byte_limit() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();
    let weights = checkpoint.weights().len();
    let ingest = |max_weights_bytes| {
        Checkpoint::from_parts_with_limits(
            checkpoint.manifest_json().to_owned(),
            checkpoint.weights().to_vec(),
            SnapshotLimits::default().with_max_weights_bytes(max_weights_bytes),
        )
    };
    let exact = ingest(weights).unwrap();
    assert_eq!(exact.manifest_json(), checkpoint.manifest_json());
    assert_eq!(exact.weights(), checkpoint.weights());
    assert!(matches!(
        ingest(weights - 1),
        Err(SnapshotError::Limit {
            what: "weights bytes"
        })
    ));
}

#[test]
fn checkpoint_ingress_rejects_dimensions_at_json_integer_boundary() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();
    let manifest: serde_json::Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();

    for path in ["observation", "action"] {
        let mut altered = manifest.clone();
        altered[path]["dim"] = serde_json::json!(1_u64 << 53);
        assert!(
            Checkpoint::from_parts(
                serde_json::to_string(&altered).unwrap(),
                checkpoint.weights().to_vec(),
            )
            .is_err()
        );
    }

    for field in ["hidden", "reward_bins"] {
        let mut altered = manifest.clone();
        altered["architecture"]["resolved_config"][field] = serde_json::json!(1_u64 << 53);
        assert!(
            Checkpoint::from_parts(
                serde_json::to_string(&altered).unwrap(),
                checkpoint.weights().to_vec(),
            )
            .is_err()
        );
    }

    let mut altered = manifest;
    altered["architecture"]["resolved_config"]["pixel"] = serde_json::json!([1_u64 << 53, 1, 1]);
    assert!(
        Checkpoint::from_parts(
            serde_json::to_string(&altered).unwrap(),
            checkpoint.weights().to_vec(),
        )
        .is_err()
    );
}

#[test]
fn model_revision_is_hex_and_roundtrips_above_json_exact_integer_range() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let mut checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();
    let mut manifest: serde_json::Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();
    let revision = format!("{:032x}", (1u128 << 100) + 17);
    manifest["model_revision"] = revision.clone().into();
    checkpoint = Checkpoint::from_parts(
        serde_json::to_string(&manifest).unwrap(),
        checkpoint.weights().to_vec(),
    )
    .unwrap();
    let restored = Model::load_checkpoint_trusted(&config, &device, checkpoint).unwrap();
    let roundtrip = restored.save_checkpoint().unwrap();
    let roundtrip_manifest: serde_json::Value =
        serde_json::from_str(roundtrip.manifest_json()).unwrap();
    assert_eq!(roundtrip_manifest["model_revision"], revision);
}

#[test]
fn checkpoint_rejects_configuration_mismatch() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();
    let mut layer = ConfigInput::default();
    layer.obs_dim = Field::Set(5);
    let other = ConfigInput::resolve_layers(&[layer]).unwrap();
    assert!(matches!(
        Model::load_checkpoint(&other, &device, checkpoint.clone()),
        Err(SnapshotError::ConfigMismatch)
    ));
    assert!(matches!(
        Model::load_checkpoint_trusted(&other, &device, checkpoint.clone()),
        Err(SnapshotError::ConfigMismatch)
    ));
    let mut layer = ConfigInput::default();
    layer.unimix = Field::Set(0.25);
    let same_topology_different_config = ConfigInput::resolve_layers(&[layer]).unwrap();
    assert!(matches!(
        Model::load_checkpoint(&same_topology_different_config, &device, checkpoint.clone()),
        Err(SnapshotError::ConfigMismatch)
    ));
    assert!(matches!(
        Model::load_checkpoint_trusted(
            &same_topology_different_config,
            &device,
            checkpoint.clone()
        ),
        Err(SnapshotError::ConfigMismatch)
    ));
    let action_dim = config.action_dim();
    let mut layer = ConfigInput::default();
    layer.action_schema = Field::Set(world_model::data::ActionSchema::Continuous {
        lower_bounds: vec![-1.0; action_dim],
        upper_bounds: vec![1.0; action_dim],
        units: vec!["meters".into(); action_dim],
        preprocessing: "identity".into(),
    });
    let different_action_meaning = ConfigInput::resolve_layers(&[layer]).unwrap();
    assert!(matches!(
        Model::load_checkpoint(&different_action_meaning, &device, checkpoint.clone()),
        Err(SnapshotError::ConfigMismatch)
    ));
    // Objective coefficients are carried separately and cannot alter model identity.
    let different_objective = world_model::dynamics::Objective::new(0.5, 0.5, 1.5).unwrap();
    assert_eq!(different_objective.free_bits(), 0.5);
    assert_eq!(different_objective.kl_scale(), 1.5);
    let restored = Model::load_checkpoint(&config, &device, checkpoint).unwrap();
    let batch = config
        .validate_batch(world_model::data::TransitionBatchInput::new(
            world_model::data::BatchShape::new(1, 1, 4, 2),
            vec![0.1, 0.2, 0.3, 0.4],
            vec![1.0, 0.0],
            vec![0.0],
            vec![1.0],
            vec![1.0],
        ))
        .unwrap();
    let losses = restored
        .losses(
            &batch,
            &different_objective,
            Noise::Keyed {
                key: NoiseKey::new(4),
                stream: StreamId::new(7),
            },
        )
        .unwrap();
    assert_eq!(losses.kl.dims(), [1]);
}

#[cfg(feature = "training")]
#[test]
fn trainer_ingress_rejects_bad_progress_optimizer_payload_and_rng_cursors() {
    use world_model::dynamics::Fitter;
    use world_model::dynamics::NoiseKey;
    use world_model::dynamics::Recipe;
    use world_model::dynamics::StreamId;
    use world_model::error::SnapshotError;
    use world_model::snapshot::RngSnapshot;
    use world_model::snapshot::StreamCursor;
    use world_model::snapshot::TrainerCheckpoint;
    use world_model::snapshot::TrainerStream;

    let device = Device::flex().autodiff();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let recipe = Recipe::default();
    let fitter = Fitter::new_with_init(
        config.clone(),
        recipe.clone(),
        &device,
        Init::Keyed(NoiseKey::new(4)),
    )
    .unwrap();
    let rng = RngSnapshot::try_new(
        NoiseKey::new(4),
        vec![StreamCursor::new(
            TrainerStream::Minibatch,
            StreamId::new(9),
            3,
        )],
    )
    .unwrap();
    let (inference, zero_step) = fitter.save_trainer(Some(&rng)).unwrap();
    assert!(matches!(
        RngSnapshot::try_new(
            NoiseKey::new(4),
            vec![
                StreamCursor::new(TrainerStream::Minibatch, StreamId::new(9), 3,),
                StreamCursor::new(TrainerStream::Minibatch, StreamId::new(10), 4,),
            ]
        ),
        Err(SnapshotError::DuplicateRngStream { .. })
    ));

    let mut duplicate_rng: serde_json::Value =
        serde_json::from_str(zero_step.manifest_json()).unwrap();
    let cursor = duplicate_rng["rng"]["streams"][0].clone();
    duplicate_rng["rng"]["streams"]
        .as_array_mut()
        .unwrap()
        .push(cursor);
    assert!(matches!(
        TrainerCheckpoint::from_parts(
            serde_json::to_string(&duplicate_rng).unwrap(),
            zero_step.optimizer_bytes().to_vec(),
            SnapshotLimits::default(),
        ),
        Err(SnapshotError::Manifest { .. })
    ));

    let mut progress_after_empty: serde_json::Value =
        serde_json::from_str(zero_step.manifest_json()).unwrap();
    progress_after_empty["progress"]["fit_steps"] = 1.into();
    assert!(matches!(
        TrainerCheckpoint::from_parts(
            serde_json::to_string(&progress_after_empty).unwrap(),
            zero_step.optimizer_bytes().to_vec(),
            SnapshotLimits::default(),
        ),
        Err(SnapshotError::Manifest { .. })
    ));

    for paths in [
        serde_json::json!(["inner.encoder", "inner.encoder"]),
        serde_json::json!(["inner.decoder", "inner.encoder"]),
        serde_json::json!([""]),
    ] {
        let mut invalid_paths: serde_json::Value =
            serde_json::from_str(zero_step.manifest_json()).unwrap();
        invalid_paths["optimizer"]["parameter_paths"] = paths;
        assert!(matches!(
            TrainerCheckpoint::from_parts(
                serde_json::to_string(&invalid_paths).unwrap(),
                zero_step.optimizer_bytes().to_vec(),
                SnapshotLimits::default(),
            ),
            Err(SnapshotError::Manifest { .. })
        ));
    }

    let malformed_optimizer = vec![0x52, 0x53, 0x53, 0x4d];
    let mut malformed_manifest: serde_json::Value =
        serde_json::from_str(zero_step.manifest_json()).unwrap();
    malformed_manifest["optimizer"]["len"] = malformed_optimizer.len().into();
    malformed_manifest["optimizer"]["sha256"] = digest(&malformed_optimizer).into();
    malformed_manifest["optimizer"]["parameter_paths"] = serde_json::json!(["inner.encoder"]);
    malformed_manifest["progress"]["fit_steps"] = 1.into();
    let malformed = TrainerCheckpoint::from_parts(
        serde_json::to_string(&malformed_manifest).unwrap(),
        malformed_optimizer,
        SnapshotLimits::default(),
    )
    .unwrap();
    assert!(matches!(
        Fitter::restore(
            config,
            recipe,
            &device,
            inference,
            malformed,
            SnapshotLimits::default(),
        ),
        Err(SnapshotError::BurnPack(_) | SnapshotError::BurnRecord(_))
    ));
}

#[cfg(feature = "checkpoint")]
fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut text, byte| {
            use std::fmt::Write;
            let _ = write!(text, "{byte:02x}");
            text
        })
}

#[test]
fn manifest_tensor_inventory_must_match_payload_exactly() {
    let device = Device::flex();
    let config = ConfigInput::resolve_layers(&[]).unwrap();
    let checkpoint = keyed_model(&config, &device).save_checkpoint().unwrap();
    let manifest: serde_json::Value = serde_json::from_str(checkpoint.manifest_json()).unwrap();

    for mutate in ["remove", "duplicate", "shape", "dtype"] {
        let mut altered = manifest.clone();
        let weights = altered["weights"].as_array_mut().unwrap();
        match mutate {
            "remove" => {
                weights.pop();
            }
            "duplicate" => {
                let first = weights[0].clone();
                weights.push(first);
            }
            "shape" => weights[0]["shape"] = serde_json::json!([999]),
            "dtype" => weights[0]["dtype"] = "F16".into(),
            _ => unreachable!(),
        }
        assert!(matches!(
            Checkpoint::from_parts(
                serde_json::to_string(&altered).unwrap(),
                checkpoint.weights().to_vec()
            ),
            Err(SnapshotError::Weights { .. })
        ));
    }
}

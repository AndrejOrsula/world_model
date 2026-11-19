use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};
use world_model::config::{Field, Init};
use world_model::data::{
    ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
};
use world_model::dynamics::{
    ConfigInput as DynamicsConfigInput, Fitter, Model, Noise, NoiseKey, Objective, Recipe, StreamId,
};
use world_model::error::{DataError, ModelError};

fn transition_batch() -> ValidatedTransitionBatch {
    ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![true, true],
        Some(ActionSchema::DiscreteOneHot { cardinality: 2 }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap()
}

fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[derive(Module, Debug)]
struct CustomEncoder {
    projection: Linear,
}

impl CustomEncoder {
    fn new(device: &Device) -> Self {
        Self {
            projection: LinearConfig::new(4, 8).init(device),
        }
    }

    fn forward(&self, observations: Tensor<3>) -> Tensor<3> {
        let [batch, steps, obs_dim] = observations.dims();
        self.projection
            .forward(observations.reshape([batch * steps, obs_dim]))
            .reshape([batch, steps, 8])
    }
}

#[derive(Module, Debug)]
struct DynamicsComposition {
    encoder: CustomEncoder,
    model: Model,
}

/// Collects every float parameter's Burn id and whether all of them were distinct.
struct ParamIds {
    seen: BTreeSet<u64>,
    all_unique: bool,
}

impl ParamIds {
    fn new() -> Self {
        Self {
            seen: BTreeSet::new(),
            all_unique: true,
        }
    }
}

impl ModuleVisitor for ParamIds {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.all_unique &= self.seen.insert(param.id.val());
    }
}

#[test]
fn external_dynamics_custom_encoder_and_model_share_one_update() {
    let batch = transition_batch();
    let device = Device::flex().autodiff();
    let mut config = DynamicsConfigInput::new(4, 2);
    config.hidden = Field::Set(8);
    config.groups = Field::Set(2);
    config.classes = Field::Set(3);
    config.feature = Field::Set(8);
    config.action_schema = Field::Set(ActionSchema::DiscreteOneHot { cardinality: 2 });
    let resolved = DynamicsConfigInput::resolve_layers(&[config]).unwrap();
    let composition = DynamicsComposition {
        encoder: CustomEncoder::new(&device),
        model: resolved
            .build_model_with_init(&device, Init::Keyed(NoiseKey::new(73)))
            .unwrap(),
    };
    let mut ids = ParamIds::new();
    composition.visit(&mut ids);
    assert!(
        ids.all_unique,
        "composed module has duplicate Burn ParamIds"
    );
    assert!(!ids.seen.is_empty());

    let observations = tensor(batch.observations().to_vec(), [1, 2, 4], &device);
    let features = composition.encoder.forward(observations);
    let losses = composition
        .model
        .losses_transitions_with_features(
            &batch,
            features,
            &Objective::default(),
            Noise::Keyed {
                key: NoiseKey::new(71),
                stream: StreamId::new(9),
            },
        )
        .unwrap();
    let before = composition
        .encoder
        .projection
        .weight
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let mut optimizer = AdamConfig::new().init();
    let gradients =
        GradientsParams::from_grads(losses.weighted_total(0.2).backward(), &composition);
    let weight_gradient = gradients
        .get::<2>(composition.encoder.projection.weight.id)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(
        weight_gradient
            .iter()
            .any(|value| value.is_finite() && *value != 0.0)
    );
    let updated = optimizer.step(1.0e-3, composition, gradients);
    let after = updated
        .encoder
        .projection
        .weight
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_ne!(
        before, after,
        "one consumer optimizer step changes encoder parameters"
    );
}

#[test]
fn external_dynamics_fitter_uses_validated_batch_and_rejects_stale_state() {
    let device = Device::flex().autodiff();
    let mut config = DynamicsConfigInput::default();
    config.action_schema = Field::Set(ActionSchema::DiscreteOneHot { cardinality: 2 });
    let config = DynamicsConfigInput::resolve_layers(&[config]).unwrap();
    let mut fitter = Fitter::new_with_init(
        config,
        Recipe::default(),
        &device,
        Init::Keyed(NoiseKey::new(79)),
    )
    .unwrap();
    let batch = transition_batch();
    let carry = fitter
        .model()
        .initial_carry(NonZeroUsize::new(1).unwrap())
        .unwrap();
    let outcome = fitter
        .step(
            &batch,
            Noise::Keyed {
                key: NoiseKey::new(4),
                stream: StreamId::new(2),
            },
        )
        .unwrap();
    assert_eq!(outcome.revision, fitter.model().revision());
    assert!(matches!(
        fitter.model().observe(
            &carry,
            tensor(vec![0.1, 0.2, 0.3, 0.4], [1, 4], &device),
            Noise::Compat,
        ),
        Err(ModelError::StaleCarry)
    ));
}

#[test]
fn external_transition_validation_rejects_invalid_shape() {
    let error = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
        BatchShape::new(1, 2, 4, 2),
        vec![0.0; 7],
        vec![0.0; 4],
        vec![true; 2],
        Some(ActionSchema::DiscreteOneHot { cardinality: 2 }),
        None,
        None,
        None,
        None,
        TransitionMetadata::default(),
    ))
    .unwrap_err();
    assert!(matches!(
        error,
        DataError::Shape {
            field: "observations",
            ..
        }
    ));
}

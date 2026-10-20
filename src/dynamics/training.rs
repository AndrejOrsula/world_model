use crate::{
    data::ValidatedTransitionBatch,
    dynamics::config::ResolvedConfig,
    dynamics::{
        carry::WeightRevision,
        losses::{DynamicsLosses, Objective},
        model::{Init, Model, PreparedTransitions},
        noise::Noise,
    },
    error::{FitError, RecipeError},
};
use burn::{
    optim::{AdamConfig, GradientsParams},
    tensor::{Device, Tensor},
};

const RECIPE_NAME: &str = "dynamics_controlled_reconstruction_kl_v1";
const RECIPE_VERSION: u32 = 1;
#[cfg(feature = "checkpoint")]
const OPTIMIZER_ID: &str = "burn_adam";
#[cfg(feature = "checkpoint")]
const OPTIMIZER_VERSION: u32 = 1;

/// Versionable training choices kept separate from inference configuration.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Recipe {
    objective: Objective,
    reconstruction_weight: f32,
    learning_rate: f64,
}

impl Recipe {
    pub fn new(objective: Objective) -> Self {
        Self {
            objective,
            reconstruction_weight: 1.0,
            learning_rate: 0.001,
        }
    }
    pub fn controlled_reconstruction_kl_v1(objective: Objective) -> Self {
        Self::new(objective)
    }
    pub fn with_reconstruction_weight(
        mut self,
        reconstruction_weight: f32,
    ) -> Result<Self, RecipeError> {
        if !reconstruction_weight.is_finite() || reconstruction_weight < 0.0 {
            return Err(RecipeError::InvalidWeight {
                field: "reconstruction_weight",
            });
        }
        self.reconstruction_weight = reconstruction_weight;
        Ok(self)
    }
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Result<Self, RecipeError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(RecipeError::InvalidLearningRate);
        }
        self.learning_rate = learning_rate;
        Ok(self)
    }
    pub fn objective(&self) -> Objective {
        self.objective
    }
    pub fn recipe_name(&self) -> &'static str {
        RECIPE_NAME
    }
    pub fn recipe_version(&self) -> u32 {
        RECIPE_VERSION
    }
    #[cfg(feature = "checkpoint")]
    pub(crate) const fn optimizer_id() -> &'static str {
        OPTIMIZER_ID
    }
    #[cfg(feature = "checkpoint")]
    pub(crate) const fn optimizer_version() -> u32 {
        OPTIMIZER_VERSION
    }
    #[cfg(feature = "checkpoint")]
    pub(crate) fn reconstruction_weight(&self) -> f32 {
        self.reconstruction_weight
    }
    #[cfg(feature = "checkpoint")]
    pub(crate) fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn weighted_total(&self, losses: &DynamicsLosses) -> Tensor<1> {
        let reconstruction_enabled = self.reconstruction_weight > 0.0;
        let kl_enabled = self.objective.kl_scale() > 0.0;
        match (reconstruction_enabled, kl_enabled) {
            (true, true) => {
                losses
                    .reconstruction
                    .clone()
                    .mul_scalar(self.reconstruction_weight)
                    + losses
                        .kl
                        .clone()
                        .mul_scalar(self.objective.kl_scale() as f32)
            }
            (true, false) => losses
                .reconstruction
                .clone()
                .mul_scalar(self.reconstruction_weight),
            (false, true) => losses
                .kl
                .clone()
                .mul_scalar(self.objective.kl_scale() as f32),
            (false, false) => unreachable!("Fitter rejects recipes with no enabled loss terms"),
        }
    }
}

impl Default for Recipe {
    fn default() -> Self {
        Self::new(Objective::default())
    }
}

/// Standalone dynamics model optimizer owner. Recipe and objective stay outside model identity.
pub struct Fitter {
    model: Model,
    recipe: Recipe,
    optimizer: burn::optim::ModuleOptimizer,
    fit_steps: u64,
}

impl std::fmt::Debug for Fitter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Fitter").finish_non_exhaustive()
    }
}

/// Unweighted losses and the model revision produced by one optimizer step.
#[must_use]
#[non_exhaustive]
pub struct FitOutcome {
    pub losses: DynamicsLosses,
    pub revision: WeightRevision,
}

impl std::fmt::Debug for FitOutcome {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FitOutcome").finish_non_exhaustive()
    }
}

/// Host-readable scalar losses from one completed fit step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitLossReport {
    pub reconstruction: f32,
    pub kl: f32,
}

impl FitOutcome {
    /// Read the one-element loss tensors asynchronously and reject malformed or non-finite data.
    pub async fn loss_report(&self) -> Result<FitLossReport, crate::error::DataError> {
        async fn read_loss(
            field: &'static str,
            tensor: Tensor<1>,
        ) -> Result<f32, crate::error::DataError> {
            if tensor.dims() != [1] {
                return Err(crate::error::DataError::Shape {
                    field,
                    expected: vec![1],
                    actual: tensor.dims().to_vec(),
                });
            }
            let values = tensor
                .into_data_async()
                .await
                .map_err(|_| crate::error::DataError::TensorReadback { field })?
                .try_to_vec::<f32>()
                .map_err(|_| crate::error::DataError::TensorReadback { field })?;
            if values.len() != 1 {
                return Err(crate::error::DataError::Shape {
                    field,
                    expected: vec![1],
                    actual: vec![values.len()],
                });
            }
            let value = values[0];
            if !value.is_finite() {
                return Err(crate::error::DataError::NonFinite { field, index: 0 });
            }
            Ok(value)
        }

        Ok(FitLossReport {
            reconstruction: read_loss("reconstruction loss", self.losses.reconstruction.clone())
                .await?,
            kl: read_loss("KL loss", self.losses.kl.clone()).await?,
        })
    }
}

/// Opaque optimizer state returned when a fitter is dismantled.
pub struct FitState {
    _optimizer: burn::optim::ModuleOptimizer,
}

impl std::fmt::Debug for FitState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FitState").finish_non_exhaustive()
    }
}

impl Fitter {
    pub fn new(config: ResolvedConfig, recipe: Recipe, device: &Device) -> Result<Self, FitError> {
        Self::new_with_init(config, recipe, device, Init::Compat)
    }

    pub fn new_with_init(
        config: ResolvedConfig,
        recipe: Recipe,
        device: &Device,
        init: Init,
    ) -> Result<Self, FitError> {
        if !device.is_autodiff() {
            return Err(crate::error::ModelError::InvalidInput(
                "training requires an autodiff device",
            )
            .into());
        }
        if recipe.reconstruction_weight == 0.0 && recipe.objective.kl_scale() == 0.0 {
            return Err(
                crate::error::ModelError::InvalidInput("recipe has no enabled loss terms").into(),
            );
        }
        let model = config.build_model_with_init(device, init)?;
        Ok(Self {
            model,
            recipe,
            optimizer: AdamConfig::new().init(),
            fit_steps: 0,
        })
    }
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Number of successful optimizer steps completed by this fitter.
    pub fn fit_steps(&self) -> u64 {
        self.fit_steps
    }
    /// Complete one bounded optimizer update as a single synchronous operation.
    /// Callers can observe cancellation only between calls; no callback or await
    /// can expose a partially updated model, optimizer, revision, or step count.
    pub fn step(
        &mut self,
        batch: &ValidatedTransitionBatch,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        self.check_step_counter()?;
        if batch.valid_rows() == 0 {
            return Err(crate::error::ModelError::InvalidInput(
                "batch has no valid observation rows",
            )
            .into());
        }
        let batch = self.model.prepare_transitions(batch)?;
        self.step_prepared(&batch, noise)
    }

    /// [`Fitter::step`] over a batch uploaded once by [`Model::prepare_transitions`] on
    /// [`Fitter::model`], so a minibatch reused across epochs is not copied to the device again.
    /// The update is the one [`Fitter::step`] makes on the same batch, bit for bit.
    pub fn step_prepared(
        &mut self,
        batch: &PreparedTransitions,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        let next_fit_steps = self.check_step_counter()?;
        let losses = self
            .model
            .losses_prepared(batch, &self.recipe.objective, noise)?;
        let total = self.recipe.weighted_total(&losses);
        let gradients = GradientsParams::from_grads(total.backward(), &self.model);
        self.model = self
            .optimizer
            .step(self.recipe.learning_rate, self.model.clone(), gradients);
        self.model.mark_updated();
        self.fit_steps = next_fit_steps;
        Ok(FitOutcome {
            losses,
            revision: self.model.revision(),
        })
    }
    fn check_step_counter(&self) -> Result<u64, FitError> {
        self.fit_steps
            .checked_add(1)
            .ok_or(FitError::StepCounterOverflow)
    }
    pub fn into_parts(self) -> (Model, FitState) {
        (
            self.model,
            FitState {
                _optimizer: self.optimizer,
            },
        )
    }

    /// Save inference weights and trainer state as separate in-memory artifacts.
    #[cfg(feature = "checkpoint")]
    pub fn save_trainer(
        &self,
        rng: Option<&crate::snapshot::RngSnapshot>,
    ) -> Result<
        (
            crate::snapshot::Checkpoint,
            crate::snapshot::TrainerCheckpoint,
        ),
        crate::error::SnapshotError,
    > {
        let inference = self.model.save_checkpoint()?;
        let optimizer_bytes = self
            .optimizer
            .to_record()
            .into_bytes()
            .map_err(crate::error::SnapshotError::BurnRecord)?;
        let reader = burn_pack::Reader::from_bytes(optimizer_bytes.clone())
            .map_err(crate::error::SnapshotError::BurnPack)?;
        let mut parameter_paths = reader.metadata().values().cloned().collect::<Vec<_>>();
        parameter_paths.sort();
        let optimizer = optimizer_bytes.to_vec();
        let manifest = crate::dynamics::snapshot::encode_trainer_manifest(
            inference.manifest_json(),
            self.model.revision().0,
            &self.recipe,
            &optimizer,
            &parameter_paths,
            self.fit_steps,
            rng,
        )?;
        let trainer = crate::snapshot::TrainerCheckpoint::from_parts(
            manifest,
            optimizer,
            crate::snapshot::SnapshotLimits::default(),
        )?;
        Ok((inference, trainer))
    }

    /// Restore inference parameters, the optimizer record, step count and optional keyed RNG state.
    #[cfg(feature = "checkpoint")]
    pub fn restore(
        config: ResolvedConfig,
        recipe: Recipe,
        device: &Device,
        inference: crate::snapshot::Checkpoint,
        trainer: crate::snapshot::TrainerCheckpoint,
        limits: crate::snapshot::SnapshotLimits,
    ) -> Result<(Self, Option<crate::snapshot::RngSnapshot>), crate::error::SnapshotError> {
        let (trainer_manifest, optimizer_bytes) = trainer.into_parts();
        let (fit_steps, rng, declared_paths) = crate::dynamics::snapshot::validate_trainer_pair(
            &inference,
            &trainer_manifest,
            &optimizer_bytes,
            &recipe,
            limits,
        )?;
        let model = Model::load_checkpoint_with_limits(&config, device, inference, limits)?;
        let optimizer_bytes = burn::tensor::Bytes::from_bytes_vec(optimizer_bytes);
        let (record_is_empty, record_tensors) =
            crate::internal::record::inspect_optimizer_record(optimizer_bytes.clone())?;
        if fit_steps == 0 && !record_is_empty {
            return Err(crate::error::SnapshotError::OptimizerProgressMismatch {
                fit_steps,
                state_tensors: record_tensors,
            });
        }
        let optimizer = if record_is_empty {
            if fit_steps != 0 {
                return Err(crate::error::SnapshotError::MissingOptimizerState {
                    path: first_parameter_path(&model, &recipe)
                        .unwrap_or_else(|| "<unknown>".into()),
                });
            }
            AdamConfig::new().init()
        } else {
            let (optimizer_bytes, expected_parameters) =
                remap_optimizer_param_ids(optimizer_bytes, &model, &recipe, &declared_paths)?;
            let expected_tensors =
                expected_parameters
                    .checked_mul(2)
                    .ok_or(crate::error::SnapshotError::Limit {
                        what: "optimizer state count",
                    })?;
            let record = burn::optim::OptimizerRecord::from_bytes(optimizer_bytes)
                .map_err(crate::error::SnapshotError::BurnRecord)?;
            let record_tensors = record.len();
            let optimizer = AdamConfig::new().init().load_record(record);
            let state_tensors = optimizer.to_record().len();
            if record_tensors != expected_tensors || state_tensors != record_tensors {
                return Err(crate::error::SnapshotError::Optimizer {
                    reason: format!(
                        "optimizer state contains {state_tensors} tensors; expected {expected_tensors} for all trainable parameters"
                    ),
                });
            }
            optimizer
        };
        Ok((
            Self {
                model,
                recipe,
                optimizer,
                fit_steps,
            },
            rng,
        ))
    }
}

#[cfg(feature = "checkpoint")]
fn first_parameter_path(model: &Model, recipe: &Recipe) -> Option<String> {
    use burn::module::{Module, ModuleVisitor, Param};

    struct FirstParameterPath<'a>(Option<String>, Vec<String>, &'a Recipe);
    impl ModuleVisitor for FirstParameterPath<'_> {
        fn visit_float<const D: usize>(&mut self, _: &Param<Tensor<D>>) {
            let path = self.1.join(".");
            if self.0.is_none() && active_optimizer_path(&path, self.2) {
                self.0 = Some(path);
            }
        }
        fn enter_module(&mut self, name: &str, _: &str) {
            self.1.push(name.to_owned());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.1.pop();
        }
    }

    let mut visitor = FirstParameterPath(None, Vec::new(), recipe);
    model.visit(&mut visitor);
    visitor.0
}

/// `SafeTensors` intentionally has no Burn `ParamId`. Collect only recipe-active parameters here;
/// the shared record helper performs the family-neutral Burnpack ID and tensor conversion.
#[cfg(feature = "checkpoint")]
fn remap_optimizer_param_ids(
    bytes: burn::tensor::Bytes,
    model: &Model,
    recipe: &Recipe,
    declared_paths: &[String],
) -> Result<(burn::tensor::Bytes, usize), crate::error::SnapshotError> {
    use burn::module::{Module, ModuleVisitor, Param};
    use std::collections::BTreeMap;

    struct ParamPaths {
        path: Vec<String>,
        ids: BTreeMap<String, u64>,
        shapes: BTreeMap<String, Vec<usize>>,
        recipe: Recipe,
    }
    impl ModuleVisitor for ParamPaths {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let path = self.path.join(".");
            if active_optimizer_path(&path, &self.recipe) {
                self.ids.insert(path.clone(), param.id.val());
                self.shapes.insert(path, param.val().dims().to_vec());
            }
        }
        fn enter_module(&mut self, name: &str, _: &str) {
            self.path.push(name.to_owned());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.pop();
        }
    }
    let mut param_paths = ParamPaths {
        path: Vec::new(),
        ids: BTreeMap::new(),
        shapes: BTreeMap::new(),
        recipe: recipe.clone(),
    };
    model.visit(&mut param_paths);
    let mut selected_ids = BTreeMap::new();
    for path in declared_paths {
        let id = param_paths.ids.get(path).copied().ok_or_else(|| {
            crate::error::SnapshotError::Optimizer {
                reason: format!("declared optimizer parameter path {path:?} is not recipe-active"),
            }
        })?;
        if selected_ids.insert(path.clone(), id).is_some() {
            return Err(crate::error::SnapshotError::Optimizer {
                reason: format!("duplicate declared optimizer parameter path {path:?}"),
            });
        }
    }
    crate::internal::record::remap_optimizer_param_ids(bytes, selected_ids, &param_paths.shapes)
}

/// Recipe v1 optimizes only paths connected to enabled reconstruction and KL losses.
/// The retained reward and continuation heads are always disconnected; the prior is inactive
/// when KL is disabled, and the decoder is inactive when reconstruction is disabled.
#[cfg(feature = "checkpoint")]
fn active_optimizer_path(path: &str, recipe: &Recipe) -> bool {
    if path.starts_with("inner.reward.") || path.starts_with("inner.continue_head.") {
        return false;
    }
    if path.starts_with("inner.decoder.") && recipe.reconstruction_weight == 0.0 {
        return false;
    }
    if path.starts_with("inner.prior.") && recipe.objective.kl_scale() == 0.0 {
        return false;
    }
    true
}

#[cfg(all(test, feature = "checkpoint", feature = "flex"))]
mod optimizer_record_tests {
    use super::*;
    use crate::{
        config::Field,
        data::{ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata},
        dynamics::noise::{NoiseKey, StreamId},
    };

    #[test]
    fn optimizer_restore_rejects_bad_ids_and_inactive_head_paths() {
        let device = Device::flex();
        let config = crate::dynamics::config::ConfigInput::resolve_layers(&[]).unwrap();
        let model = config.build_model(&device).unwrap();
        let active_path = first_parameter_path(&model, &Recipe::default()).unwrap();

        let bad_id = burn_pack::Writer::new(Vec::new())
            .with_metadata("not-an-id", "inner.encoder")
            .into_bytes()
            .unwrap();
        assert!(matches!(
            remap_optimizer_param_ids(
                burn::tensor::Bytes::from_bytes_vec(bad_id.to_vec()),
                &model,
                &Recipe::default(),
                std::slice::from_ref(&active_path),
            ),
            Err(crate::error::SnapshotError::Optimizer { reason })
                if reason == "invalid optimizer parameter ID"
        ));

        let inactive_path = burn_pack::Writer::new(Vec::new())
            .with_metadata("1", "inner.reward.fake")
            .into_bytes()
            .unwrap();
        assert!(matches!(
            remap_optimizer_param_ids(
                burn::tensor::Bytes::from_bytes_vec(inactive_path.to_vec()),
                &model,
                &Recipe::default(),
                std::slice::from_ref(&active_path),
            ),
            Err(crate::error::SnapshotError::Optimizer { reason })
                if reason.contains("absent from restored model")
        ));
    }

    #[test]
    fn restoring_optimizer_moments_diverges_from_fresh_optimizer_control() {
        let device = Device::flex().autodiff();
        let config = crate::dynamics::config::ConfigInput::resolve_layers(&[
            crate::dynamics::config::ConfigInput {
                hidden: Field::Set(8),
                groups: Field::Set(2),
                classes: Field::Set(3),
                feature: Field::Set(8),
                n_actions: Field::Set(1),
                action_schema: Field::Set(ActionSchema::Continuous {
                    lower_bounds: vec![-1.0],
                    upper_bounds: vec![1.0],
                    units: vec!["control".into()],
                    preprocessing: "identity".into(),
                }),
                ..Default::default()
            },
        ])
        .unwrap();
        let recipe = Recipe::default();
        let mut trained = Fitter::new_with_init(
            config.clone(),
            recipe.clone(),
            &device,
            Init::Keyed(NoiseKey::new(509)),
        )
        .unwrap();
        let batch = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
            BatchShape::new(1, 2, 4, 1),
            vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
            vec![0.0, 0.5],
            vec![true, true],
            Some(ActionSchema::Continuous {
                lower_bounds: vec![-1.0],
                upper_bounds: vec![1.0],
                units: vec!["control".into()],
                preprocessing: "identity".into(),
            }),
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        ))
        .unwrap();
        let noise = |stream| Noise::Keyed {
            key: NoiseKey::new(0x1234),
            stream: StreamId::new(stream),
        };
        for stream in 0..3 {
            drop(trained.step(&batch, noise(stream)).unwrap());
        }

        let (inference, trainer) = trained.save_trainer(None).unwrap();
        let (mut resumed, _) = Fitter::restore(
            config,
            recipe.clone(),
            &device,
            inference,
            trainer,
            crate::snapshot::SnapshotLimits::default(),
        )
        .unwrap();
        let mut fresh = Fitter {
            model: resumed.model.clone(),
            recipe,
            optimizer: AdamConfig::new().init(),
            fit_steps: resumed.fit_steps,
        };

        let restored_outcome = resumed.step(&batch, noise(3)).unwrap();
        let fresh_outcome = fresh.step(&batch, noise(3)).unwrap();
        assert_eq!(
            restored_outcome
                .losses
                .reconstruction
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            fresh_outcome
                .losses
                .reconstruction
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        );
        assert_ne!(
            resumed.model.save_checkpoint().unwrap().weights(),
            fresh.model.save_checkpoint().unwrap().weights(),
            "restored Adam moments must change the next update versus a fresh optimizer"
        );
    }
}

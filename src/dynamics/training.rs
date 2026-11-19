//! Dynamics model training: a versioned [`Recipe`] and a [`Fitter`] that owns the model and its
//! Adam optimizer, with trainer checkpoint save and restore under the `checkpoint` feature.

use std::fmt::{Debug, Formatter};
use std::future::Future;

use burn::backend::ExecutionError;
#[cfg(feature = "checkpoint")]
use burn::optim::OptimizerRecord;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
#[cfg(feature = "checkpoint")]
use burn::tensor::Bytes;
use burn::tensor::{Device, Tensor, TensorData};
#[cfg(feature = "checkpoint")]
use burn_pack::Reader;

use crate::data::ValidatedTransitionBatch;
use crate::dynamics::carry::WeightRevision;
use crate::dynamics::config::ResolvedConfig;
use crate::dynamics::losses::{DynamicsLosses, Objective};
use crate::dynamics::model::{Init, Model, PreparedTransitions};
use crate::dynamics::noise::Noise;
#[cfg(feature = "checkpoint")]
use crate::error::SnapshotError;
use crate::error::{DataError, FitError, ModelError, RecipeError};
#[cfg(feature = "checkpoint")]
use crate::snapshot::Checkpoint;
#[cfg(feature = "checkpoint")]
use crate::snapshot::RngSnapshot;
#[cfg(feature = "checkpoint")]
use crate::snapshot::SnapshotLimits;
#[cfg(feature = "checkpoint")]
use crate::snapshot::TrainerCheckpoint;

const RECIPE_NAME: &str = "dynamics_controlled_reconstruction_kl_v1";
const RECIPE_VERSION: u32 = 1;
#[cfg(feature = "checkpoint")]
const OPTIMIZER_ID: &str = "burn_adam";
#[cfg(feature = "checkpoint")]
const OPTIMIZER_VERSION: u32 = 1;

/// Versionable training choices kept separate from inference configuration.
///
/// A recipe combines an [`Objective`] with a reconstruction weight and learning rate. The
/// default recipe uses [`Objective::default`], reconstruction weight `1.0`, and learning rate
/// `0.001`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Recipe {
    objective: Objective,
    reconstruction_weight: f32,
    learning_rate: f64,
}

impl Recipe {
    /// Create a recipe with the given objective and default scalar settings.
    ///
    /// The reconstruction weight defaults to `1.0`; the learning rate defaults to `0.001`.
    pub fn new(objective: Objective) -> Self {
        Self {
            objective,
            reconstruction_weight: 1.0,
            learning_rate: 0.001,
        }
    }
    /// Create the version 1 controlled reconstruction and KL recipe.
    ///
    /// This currently has the same defaults as [`Self::new`]. Its stable recipe name and version
    /// identify the training choices in trainer checkpoints.
    pub fn controlled_reconstruction_kl_v1(objective: Objective) -> Self {
        Self::new(objective)
    }
    /// Set the reconstruction loss multiplier.
    ///
    /// Zero disables the reconstruction term. The value must be finite and nonnegative.
    ///
    /// # Errors
    ///
    /// Returns [`RecipeError::InvalidWeight`] if the value is negative or non-finite.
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
    /// Set the optimizer learning rate.
    ///
    /// The value must be finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`RecipeError::InvalidLearningRate`] if the value is zero, negative, or non-finite.
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Result<Self, RecipeError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(RecipeError::InvalidLearningRate);
        }
        self.learning_rate = learning_rate;
        Ok(self)
    }
    /// Return the objective used to compute the KL term.
    pub fn objective(&self) -> Objective {
        self.objective
    }
    /// Return the stable recipe name used by trainer checkpoints.
    pub fn recipe_name(&self) -> &'static str {
        RECIPE_NAME
    }
    /// Return the recipe format version used by trainer checkpoints.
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
    /// Build the default recipe from [`Objective::default`] and default scalar settings.
    fn default() -> Self {
        Self::new(Objective::default())
    }
}

/// Owns a dynamics model, its optimizer, the training [`Recipe`], and successful-step count.
///
/// Recipe and objective stay outside model identity. Construct a fitter with an autodiff device;
/// inspect its inference model through [`Self::model`] and completed optimizer steps through
/// [`Self::fit_steps`]. [`Self::into_parts`] transfers the model and opaque optimizer state out.
pub struct Fitter {
    model: Model,
    recipe: Recipe,
    optimizer: ModuleOptimizer,
    fit_steps: u64,
}

impl Debug for Fitter {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Fitter").finish_non_exhaustive()
    }
}

/// Unweighted losses and the model revision produced by one optimizer step.
#[must_use]
#[non_exhaustive]
pub struct FitOutcome {
    /// Terms computed from the weights before this step's update, before the recipe's
    /// reconstruction weight and KL scale are applied.
    pub losses: DynamicsLosses,
    /// The fresh revision of the updated model; carries and posteriors from before the step no
    /// longer match it.
    pub revision: WeightRevision,
}

impl Debug for FitOutcome {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FitOutcome").finish_non_exhaustive()
    }
}

/// Host-readable scalar losses from one completed fit step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitLossReport {
    /// Finite value of [`FitOutcome::losses`]' reconstruction term, before recipe weighting.
    pub reconstruction: f32,
    /// Finite value of [`FitOutcome::losses`]' KL term, before the KL scale.
    pub kl: f32,
}

impl FitOutcome {
    /// Read loss tensors asynchronously and reject malformed or non-finite data.
    ///
    /// Backend readback failures return [`FitError::Readback`] with Burn's typed source;
    /// malformed loss data returns [`FitError::Data`].
    pub async fn loss_report(&self) -> Result<FitLossReport, FitError> {
        async fn read_tensor_loss(field: &'static str, tensor: Tensor<1>) -> Result<f32, FitError> {
            read_loss_data(field, tensor.into_data_async()).await
        }

        Ok(FitLossReport {
            reconstruction: read_tensor_loss(
                "reconstruction loss",
                self.losses.reconstruction.clone(),
            )
            .await?,
            kl: read_tensor_loss("KL loss", self.losses.kl.clone()).await?,
        })
    }
}

async fn read_loss_data<F>(field: &'static str, readback: F) -> Result<f32, FitError>
where
    F: Future<Output = Result<TensorData, ExecutionError>>,
{
    let data = readback.await.map_err(FitError::Readback)?;
    let value = scalar(field, &data)?;
    if !value.is_finite() {
        return Err(DataError::NonFinite { field, index: 0 }.into());
    }
    Ok(value)
}

fn validate_total(data: TensorData) -> Result<(), FitError> {
    if !scalar("weighted total", &data)?.is_finite() {
        return Err(FitError::NonFiniteTotal);
    }
    Ok(())
}

/// The single `f32` of shape-`[1]` readback data. Burn's `TensorData` keeps its byte length
/// equal to shape times element size, so shape `[1]` holds exactly one value.
fn scalar(field: &'static str, data: &TensorData) -> Result<f32, DataError> {
    if data.shape().as_slice() != [1] {
        return Err(DataError::Shape {
            field,
            expected: vec![1],
            actual: data.shape().to_vec(),
        });
    }
    let values = data
        .as_slice::<f32>()
        .map_err(|_| DataError::TensorReadback { field })?;
    Ok(values[0])
}

/// Opaque optimizer state returned when a fitter is dismantled.
pub struct FitState {
    _optimizer: ModuleOptimizer,
}

impl Debug for FitState {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FitState").finish_non_exhaustive()
    }
}

impl Fitter {
    /// Create a fitter using compatibility initialization.
    ///
    /// The fitter owns the newly initialized model and optimizer.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is not an autodiff device, the recipe enables no loss terms,
    /// or model construction fails.
    pub fn new(config: ResolvedConfig, recipe: Recipe, device: &Device) -> Result<Self, FitError> {
        Self::new_with_init(config, recipe, device, Init::Compat)
    }

    /// Create a fitter with the requested model initialization strategy.
    ///
    /// The fitter owns the newly initialized model and optimizer. `recipe` is retained as the
    /// training configuration and is separate from model identity.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is not an autodiff device, the recipe enables no loss terms,
    /// or model construction fails.
    pub fn new_with_init(
        config: ResolvedConfig,
        recipe: Recipe,
        device: &Device,
        init: Init,
    ) -> Result<Self, FitError> {
        if !device.is_autodiff() {
            return Err(ModelError::InvalidInput("training requires an autodiff device").into());
        }
        if recipe.reconstruction_weight == 0.0 && recipe.objective.kl_scale() == 0.0 {
            return Err(ModelError::InvalidInput("recipe has no enabled loss terms").into());
        }
        let model = config.build_model_with_init(device, init)?;
        Ok(Self {
            model,
            recipe,
            optimizer: AdamConfig::new().init(),
            fit_steps: 0,
        })
    }
    /// Borrow the inference model owned by this fitter.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Return the number of successful optimizer steps completed by this fitter.
    pub fn fit_steps(&self) -> u64 {
        self.fit_steps
    }
    /// Complete one synchronous update after checking the recipe-weighted total.
    ///
    /// Equivalent to [`Self::step_checked`]. Requires synchronous device readback;
    /// use [`Self::step_checked_async`] on async-only backends.
    pub fn step(
        &mut self,
        batch: &ValidatedTransitionBatch,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        self.step_checked(batch, noise)
    }

    /// Read the weighted total before backward or optimizer mutation.
    ///
    /// A non-finite total returns [`FitError::NonFiniteTotal`]. Readback errors return
    /// [`FitError::Readback`] with Burn's typed source; malformed scalar data returns
    /// [`FitError::Data`]. These leave parameters, optimizer, step count and revision unchanged.
    /// Backend panics propagate; there is no rollback guarantee once backward or optimizer
    /// execution starts. Finite loss does not guarantee finite gradients or updated weights.
    /// Synchronous readback must be supported by the backend (Burn may panic otherwise).
    pub fn step_checked(
        &mut self,
        batch: &ValidatedTransitionBatch,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        let batch = self.prepare_checked(batch)?;
        self.step_prepared(&batch, noise)
    }

    /// [`Fitter::step`] over a batch uploaded once by [`Model::prepare_transitions`] on
    /// [`Fitter::model`], so a minibatch reused across epochs is not copied to the device again.
    /// With the same `Noise::Keyed` value this makes the same update as [`Fitter::step`], bit for
    /// bit. `Noise::Compat` draws from the backend's global random stream on every call, so two
    /// calls need not match.
    /// Checks the weighted total synchronously with [`Self::step_checked`]'s error contract.
    pub fn step_prepared(
        &mut self,
        batch: &PreparedTransitions,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        let (losses, total, next_fit_steps) = self.step_loss(batch, noise)?;
        let data = total.clone().try_into_data().map_err(FitError::Readback)?;
        validate_total(data)?;
        Ok(self.apply_step(losses, total, next_fit_steps))
    }

    /// Checked update with asynchronous weighted-total readback, for backends without synchronous
    /// readback such as WebGPU (browser WebGPU training is untested).
    ///
    /// Errors have [`Self::step_checked`]'s contract. Dropping this future before polling it or
    /// while readback is pending leaves parameters, optimizer, step count and revision unchanged.
    /// Already-dispatched device work and RNG consumption are outside this guarantee. After
    /// successful readback and the finite check, backward, optimizer execution and progress
    /// publication run without another await. Backend failure during that phase has no rollback
    /// guarantee. [`FitOutcome::loss_report`] remains an optional, separate pair of readbacks.
    pub async fn step_checked_async(
        &mut self,
        batch: &ValidatedTransitionBatch,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        let batch = self.prepare_checked(batch)?;
        self.step_prepared_checked_async(&batch, noise).await
    }

    /// [`Self::step_checked_async`] over an uploaded batch, with the same transaction, cancellation
    /// and backend-failure contract. Reuse batches from [`Model::prepare_transitions`].
    pub async fn step_prepared_checked_async(
        &mut self,
        batch: &PreparedTransitions,
        noise: Noise,
    ) -> Result<FitOutcome, FitError> {
        self.step_prepared_with_readback(batch, noise, Tensor::into_data_async)
            .await
    }

    // Operation-specific seam for device readback: tests can hold the external read pending or
    // return Burn's execution errors without substituting the model or optimizer.
    async fn step_prepared_with_readback<F>(
        &mut self,
        batch: &PreparedTransitions,
        noise: Noise,
        read: impl FnOnce(Tensor<1>) -> F,
    ) -> Result<FitOutcome, FitError>
    where
        F: Future<Output = Result<TensorData, ExecutionError>>,
    {
        let (losses, total, next_fit_steps) = self.step_loss(batch, noise)?;
        let data = read(total.clone()).await.map_err(FitError::Readback)?;
        validate_total(data)?;
        Ok(self.apply_step(losses, total, next_fit_steps))
    }

    fn step_loss(
        &self,
        batch: &PreparedTransitions,
        noise: Noise,
    ) -> Result<(DynamicsLosses, Tensor<1>, u64), FitError> {
        let next_fit_steps = self.check_step_counter()?;
        let losses = self
            .model
            .losses_prepared(batch, &self.recipe.objective, noise)?;
        let total = self.recipe.weighted_total(&losses);
        Ok((losses, total, next_fit_steps))
    }

    fn apply_step(
        &mut self,
        losses: DynamicsLosses,
        total: Tensor<1>,
        next_fit_steps: u64,
    ) -> FitOutcome {
        let gradients = GradientsParams::from_grads(total.backward(), &self.model);
        self.model = self
            .optimizer
            .step(self.recipe.learning_rate, self.model.clone(), gradients);
        self.model.mark_updated();
        self.fit_steps = next_fit_steps;
        FitOutcome {
            losses,
            revision: self.model.revision(),
        }
    }
    /// The checks [`Self::step_checked`] and [`Self::step_checked_async`] run before uploading:
    /// step counter headroom, then at least one valid row.
    fn prepare_checked(
        &self,
        batch: &ValidatedTransitionBatch,
    ) -> Result<PreparedTransitions, FitError> {
        self.check_step_counter()?;
        if batch.valid_rows() == 0 {
            return Err(ModelError::InvalidInput("batch has no valid observation rows").into());
        }
        Ok(self.model.prepare_transitions(batch)?)
    }
    fn check_step_counter(&self) -> Result<u64, FitError> {
        self.fit_steps
            .checked_add(1)
            .ok_or(FitError::StepCounterOverflow)
    }
    /// Consume the fitter and transfer out its model and opaque optimizer state.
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
        rng: Option<&RngSnapshot>,
    ) -> Result<(Checkpoint, TrainerCheckpoint), SnapshotError> {
        let inference = self.model.save_checkpoint()?;
        let optimizer_bytes = self
            .optimizer
            .to_record()
            .into_bytes()
            .map_err(SnapshotError::BurnRecord)?;
        let reader =
            Reader::from_bytes(optimizer_bytes.clone()).map_err(SnapshotError::BurnPack)?;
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
        let trainer =
            TrainerCheckpoint::from_parts(manifest, optimizer, SnapshotLimits::default())?;
        Ok((inference, trainer))
    }

    /// Restore inference parameters, the optimizer record, step count and optional keyed RNG state.
    #[cfg(feature = "checkpoint")]
    pub fn restore(
        config: ResolvedConfig,
        recipe: Recipe,
        device: &Device,
        inference: Checkpoint,
        trainer: TrainerCheckpoint,
        limits: SnapshotLimits,
    ) -> Result<(Self, Option<RngSnapshot>), SnapshotError> {
        let (trainer_manifest, optimizer_bytes) = trainer.into_parts();
        let (fit_steps, rng, declared_paths) = crate::dynamics::snapshot::validate_trainer_pair(
            &inference,
            &trainer_manifest,
            &optimizer_bytes,
            &recipe,
            limits,
        )?;
        let model = Model::load_checkpoint_with_limits(&config, device, inference, limits)?;
        let optimizer =
            restore_optimizer(optimizer_bytes, fit_steps, &model, &recipe, &declared_paths)?;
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

/// The optimizer for a restored `model` after `fit_steps` updates: a fresh Adam for an empty
/// record at step zero, the record's moments for a populated one after progress. An empty record
/// after progress and a populated one at step zero are refused.
#[cfg(feature = "checkpoint")]
fn restore_optimizer(
    optimizer_bytes: Vec<u8>,
    fit_steps: u64,
    model: &Model,
    recipe: &Recipe,
    declared_paths: &[String],
) -> Result<ModuleOptimizer, SnapshotError> {
    let optimizer_bytes = Bytes::from_bytes_vec(optimizer_bytes);
    let (record_is_empty, record_tensors) =
        crate::internal::record::inspect_optimizer_record(optimizer_bytes.clone())?;
    match (record_is_empty, fit_steps) {
        (true, 0) => Ok(AdamConfig::new().init()),
        (true, _) => Err(SnapshotError::MissingOptimizerState {
            path: first_parameter_path(model, recipe).unwrap_or_else(|| "<unknown>".into()),
        }),
        (false, 0) => Err(SnapshotError::OptimizerProgressMismatch {
            fit_steps,
            state_tensors: record_tensors,
        }),
        (false, _) => load_optimizer_record(optimizer_bytes, model, recipe, declared_paths),
    }
}

/// Loads a populated optimizer record after rebinding it to `model`'s parameter IDs, requiring
/// exactly two Adam moment tensors for each parameter the rebinding expects.
#[cfg(feature = "checkpoint")]
fn load_optimizer_record(
    optimizer_bytes: Bytes,
    model: &Model,
    recipe: &Recipe,
    declared_paths: &[String],
) -> Result<ModuleOptimizer, SnapshotError> {
    let (optimizer_bytes, expected_parameters) =
        remap_optimizer_param_ids(optimizer_bytes, model, recipe, declared_paths)?;
    let expected_tensors = expected_parameters
        .checked_mul(2)
        .ok_or(SnapshotError::Limit {
            what: "optimizer state count",
        })?;
    let record = OptimizerRecord::from_bytes(optimizer_bytes).map_err(SnapshotError::BurnRecord)?;
    let record_tensors = record.len();
    let optimizer = AdamConfig::new().init().load_record(record);
    let state_tensors = optimizer.to_record().len();
    if record_tensors != expected_tensors || state_tensors != record_tensors {
        return Err(SnapshotError::Optimizer {
            reason: format!(
                "optimizer state contains {state_tensors} tensors; expected {expected_tensors} for all trainable parameters"
            ),
        });
    }
    Ok(optimizer)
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
    bytes: Bytes,
    model: &Model,
    recipe: &Recipe,
    declared_paths: &[String],
) -> Result<(Bytes, usize), SnapshotError> {
    use std::collections::BTreeMap;

    use burn::module::{Module, ModuleVisitor, Param};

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
        let id = param_paths
            .ids
            .get(path)
            .copied()
            .ok_or_else(|| SnapshotError::Optimizer {
                reason: format!("declared optimizer parameter path {path:?} is not recipe-active"),
            })?;
        if selected_ids.insert(path.clone(), id).is_some() {
            return Err(SnapshotError::Optimizer {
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
    use burn::tensor::Bytes;
    use burn_pack::Writer;

    use super::*;
    use crate::config::Field;
    use crate::data::{ActionSchema, BatchShape, TransitionDataInput, TransitionMetadata};
    use crate::dynamics::config::ConfigInput;
    use crate::dynamics::noise::{NoiseKey, StreamId};
    use crate::error::SnapshotError;
    use crate::internal::test_rng::FlexRngGuard;
    use crate::snapshot::SnapshotLimits;

    #[test]
    fn optimizer_restore_rejects_bad_ids_and_inactive_head_paths() {
        let device = Device::flex();
        let config = ConfigInput::resolve_layers(&[]).unwrap();
        let model = config
            .build_model_with_init(&device, Init::Keyed(NoiseKey::new(0x0a)))
            .unwrap();
        let active_path = first_parameter_path(&model, &Recipe::default()).unwrap();

        let bad_id = Writer::new(Vec::new())
            .with_metadata("not-an-id", "inner.encoder")
            .into_bytes()
            .unwrap();
        assert!(matches!(
            remap_optimizer_param_ids(
                Bytes::from_bytes_vec(bad_id.to_vec()),
                &model,
                &Recipe::default(),
                std::slice::from_ref(&active_path),
            ),
            Err(SnapshotError::Optimizer { reason })
                if reason == "invalid optimizer parameter ID"
        ));

        let inactive_path = Writer::new(Vec::new())
            .with_metadata("1", "inner.reward.fake")
            .into_bytes()
            .unwrap();
        assert!(matches!(
            remap_optimizer_param_ids(
                Bytes::from_bytes_vec(inactive_path.to_vec()),
                &model,
                &Recipe::default(),
                std::slice::from_ref(&active_path),
            ),
            Err(SnapshotError::Optimizer { reason })
                if reason.contains("absent from restored model")
        ));
    }

    #[test]
    fn restoring_optimizer_moments_diverges_from_fresh_optimizer_control() {
        // `Fitter::restore` builds its model with compatibility initializers before loading the
        // weights, so it draws from Flex's global RNG.
        let _rng = FlexRngGuard::lock();
        let device = Device::flex().autodiff();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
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
        }])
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
            SnapshotLimits::default(),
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

#[cfg(all(test, feature = "checkpoint", feature = "flex"))]
mod checked_readback_tests {
    use std::cell::Cell;
    use std::future;
    use std::panic::AssertUnwindSafe;
    use std::task::{Context, Poll, Waker};

    use burn::backend::ExecutionError;

    use super::*;
    use crate::config::Field;
    use crate::data::{BatchShape, TransitionDataInput, TransitionMetadata};
    use crate::dynamics::{ConfigInput, NoiseKey, StreamId};
    use crate::error::DataError;

    fn setup() -> (Fitter, PreparedTransitions) {
        let device = Device::flex().autodiff();
        let config = ConfigInput::resolve_layers(&[ConfigInput {
            hidden: Field::Set(8),
            feature: Field::Set(8),
            groups: Field::Set(2),
            classes: Field::Set(3),
            ..Default::default()
        }])
        .expect("readback test config resolves");
        let data = ValidatedTransitionBatch::try_from(TransitionDataInput::new(
            BatchShape::new(1, 2, config.obs_dim(), config.action_dim()),
            vec![0.1; 2 * config.obs_dim()],
            vec![0.0; 2 * config.action_dim()],
            vec![true; 2],
            Some(config.action_schema().clone()),
            None,
            None,
            None,
            None,
            TransitionMetadata::default(),
        ))
        .expect("readback test batch validates");
        let mut fitter = Fitter::new_with_init(
            config,
            Recipe::default(),
            &device,
            Init::Keyed(NoiseKey::new(53)),
        )
        .expect("readback test fitter initializes");
        drop(
            fitter
                .step(&data, noise())
                .expect("initial step populates Adam"),
        );
        let prepared = fitter
            .model()
            .prepare_transitions(&data)
            .expect("test batch uploads");
        (fitter, prepared)
    }

    fn noise() -> Noise {
        Noise::Keyed {
            key: NoiseKey::new(9),
            stream: StreamId::new(1),
        }
    }

    // Public checkpoint parts expose weights, populated Adam state, progress and revision.
    fn state(fitter: &Fitter) -> (Vec<u8>, Vec<u8>, String, WeightRevision, u64) {
        let (inference, trainer) = fitter.save_trainer(None).expect("test trainer saves");
        (
            inference.weights().to_vec(),
            trainer.optimizer_bytes().to_vec(),
            trainer.manifest_json().to_owned(),
            fitter.model().revision(),
            fitter.fit_steps(),
        )
    }

    #[test]
    fn loss_report_readback_preserves_burn_execution_error() {
        let mut context = Context::from_waker(Waker::noop());
        let error = ExecutionError::generic("loss readback failed");
        let mut future = Box::pin(read_loss_data(
            "reconstruction loss",
            future::ready(Err(error)),
        ));
        let Poll::Ready(Err(error)) = future.as_mut().poll(&mut context) else {
            panic!("failed loss readback must return an error");
        };
        assert!(matches!(error, FitError::Readback(_)));
        let source = std::error::Error::source(&error).expect("Burn readback source preserved");
        assert!(source.downcast_ref::<ExecutionError>().is_some());
    }

    #[test]
    fn loss_readback_reports_its_field_shape_and_non_finite_index() {
        let read = |data: TensorData| {
            let mut context = Context::from_waker(Waker::noop());
            let mut future = Box::pin(read_loss_data("KL loss", future::ready(Ok(data))));
            let Poll::Ready(result) = future.as_mut().poll(&mut context) else {
                panic!("a ready readback finishes in one poll");
            };
            result
        };
        assert!(matches!(
            read(TensorData::new(vec![1.0_f32, 2.0], [2])),
            Err(FitError::Data(DataError::Shape {
                field: "KL loss",
                expected,
                actual,
            })) if expected == [1] && actual == [2]
        ));
        assert!(matches!(
            read(TensorData::new(vec![f32::NAN], [1])),
            Err(FitError::Data(DataError::NonFinite {
                field: "KL loss",
                index: 0,
            }))
        ));
        assert!(matches!(read(TensorData::new(vec![0.5_f32], [1])), Ok(0.5)));
    }

    #[test]
    fn execution_errors_and_malformed_readbacks_preserve_trainer() {
        let (mut fitter, batch) = setup();
        let before = state(&fitter);
        let mut context = Context::from_waker(Waker::noop());
        // Flex's readback always returns Ok; inject each of Burn's real execution-error kinds
        // at the external readback boundary, without replacing the model or optimizer.
        for error in [
            ExecutionError::generic("readback failed"),
            ExecutionError::with_context("device execution failed"),
            ExecutionError::device_poisoned("device lost"),
        ] {
            let mut future = Box::pin(
                fitter.step_prepared_with_readback(&batch, noise(), |_| future::ready(Err(error))),
            );
            let Poll::Ready(Err(error)) = future.as_mut().poll(&mut context) else {
                panic!("failed readback must return an error");
            };
            assert!(matches!(error, FitError::Readback(_)));
            let source =
                std::error::Error::source(&error).expect("Burn readback cause is preserved");
            assert!(source.downcast_ref::<ExecutionError>().is_some());
            drop(future);
            assert_eq!(before, state(&fitter));
        }
        for data in [
            TensorData::new(vec![1.0_f32, 2.0], [2]),
            TensorData::new(vec![1_i32], [1]),
        ] {
            let mut future = Box::pin(
                fitter.step_prepared_with_readback(&batch, noise(), |_| future::ready(Ok(data))),
            );
            assert!(matches!(
                future.as_mut().poll(&mut context),
                Poll::Ready(Err(FitError::Data(_)))
            ));
            drop(future);
            assert_eq!(before, state(&fitter));
        }
    }

    #[test]
    fn dropping_pending_readback_preserves_trainer() {
        let (mut fitter, batch) = setup();
        let before = state(&fitter);
        let polls = Cell::new(0);
        let mut context = Context::from_waker(Waker::noop());
        let mut future = Box::pin(fitter.step_prepared_with_readback(&batch, noise(), |_| {
            future::poll_fn(|_| {
                polls.set(polls.get() + 1);
                Poll::Pending
            })
        }));
        assert!(future.as_mut().poll(&mut context).is_pending());
        assert_eq!(polls.get(), 1, "cancellation must reach device readback");
        drop(future);
        assert_eq!(before, state(&fitter));
    }

    #[test]
    fn ready_readback_finishes_update_in_the_same_poll() {
        let (mut fitter, batch) = setup();
        let before = state(&fitter);
        let ready_to_read = Cell::new(false);
        let mut context = Context::from_waker(Waker::noop());
        let mut future = Box::pin(
            fitter.step_prepared_with_readback(&batch, noise(), |total| {
                let readiness = &ready_to_read;
                future::poll_fn(move |_| {
                    if readiness.get() {
                        Poll::Ready(total.clone().try_into_data())
                    } else {
                        Poll::Pending
                    }
                })
            }),
        );
        assert!(future.as_mut().poll(&mut context).is_pending());
        ready_to_read.set(true);
        let Poll::Ready(Ok(outcome)) = future.as_mut().poll(&mut context) else {
            panic!("successful readback must commit without another suspension");
        };
        drop(future);
        assert_eq!(fitter.fit_steps(), before.4 + 1);
        assert_eq!(fitter.model().revision(), outcome.revision);
        assert_ne!(outcome.revision, before.3);
        let after = state(&fitter);
        assert_ne!(before.0, after.0);
        assert_ne!(before.1, after.1);
        drop(outcome);
        assert_eq!(after, state(&fitter));
    }

    #[test]
    fn readback_panic_propagates_before_optimizer_mutation() {
        let (mut fitter, batch) = setup();
        let before = state(&fitter);
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut context = Context::from_waker(Waker::noop());
            let mut future = Box::pin(fitter.step_prepared_with_readback(
                &batch,
                noise(),
                |_| async { panic!("backend readback panic") },
            ));
            let _ = future.as_mut().poll(&mut context);
        }));
        assert!(result.is_err());
        assert_eq!(before, state(&fitter));
    }
}

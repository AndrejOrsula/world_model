//! Documentation tests that check that public types cannot be forged or matched exhaustively.

/// Checked inputs and resolved configurations come only from their validating constructors.
///
/// ```compile_fail
/// use world_model::dynamics::ResolvedConfig;
///
/// let _forged = ResolvedConfig { raw: unreachable!() };
/// ```
///
/// ```compile_fail,E0423
/// use world_model::data::{
///     BatchShape, TransitionDataInput, TransitionMetadata, ValidatedTransitionBatch,
/// };
///
/// let input = TransitionDataInput::new(
///     BatchShape::new(1, 1, 1, 1),
///     vec![0.0],
///     vec![0.0],
///     vec![true],
///     None,
///     None,
///     None,
///     None,
///     None,
///     TransitionMetadata::default(),
/// );
/// let _forged = ValidatedTransitionBatch(input);
/// ```
pub struct PrivateFields;

/// Configuration structs and error enums are non-exhaustive.
///
/// ```compile_fail,E0639
/// use world_model::config::Field;
/// use world_model::dynamics::ConfigInput;
///
/// let _layer = ConfigInput {
///     obs_dim: Field::Set(4),
///     ..Default::default()
/// };
/// ```
///
/// ```compile_fail,E0639
/// use world_model::unstable::DynamicsConfig;
///
/// let _config = DynamicsConfig {
///     obs_dim: 4,
///     ..DynamicsConfig::default()
/// };
/// ```
///
/// ```compile_fail,E0004
/// use world_model::unstable::TwohotError;
///
/// fn describe(error: TwohotError) -> &'static str {
///     match error {
///         TwohotError::InvalidBins => "bins",
///         TwohotError::UnrepresentableGrid => "grid",
///         TwohotError::NonFiniteTarget => "target",
///         TwohotError::OutputLength { .. } => "length",
///     }
/// }
/// ```
pub struct NonExhaustive;

/// The README example compiles and runs.
#[cfg(feature = "flex")]
#[doc = include_str!("../README.md")]
pub struct Readme;

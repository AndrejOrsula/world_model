//! Layered configuration fields, their resolution provenance, and options shared by model
//! families.

use crate::data::ActionSchema;
use crate::error::ConfigError;
use crate::internal::random::NoiseKey;

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
/// One layer's operation for a configuration field.
///
/// Layers are applied in slice order. `Inherit` leaves the value and provenance from the
/// previous layer unchanged; each other variant replaces both. The field's resolver determines
/// whether `ResetDefault` and `Clear` are accepted and what value they produce.
pub enum Field<T> {
    /// Keep the value and provenance established by defaults or earlier layers.
    #[default]
    Inherit,
    /// Set the field to this value.
    Set(T),
    /// When accepted, restore the resolver-defined default, or unset a derived field.
    ResetDefault,
    /// Remove an optional value; required fields reject this operation.
    Clear,
}

/// One component of a packed mixed observation, in packing order.
///
/// A family's `mixed` configuration field lists the components of its flat observation row end
/// to end: a `State` part is `dim` raw values and a `Pixels` part is one flattened
/// `channels × height × width` image in CHW order. Offsets follow from the order, and the widths
/// must sum to the configured observation width. Each part has its own encoder branch (an MLP
/// for state, the convolutional encoder for pixels), fused into one latent feature vector.
/// Selecting a mixed encoder adds a `mixed` member to the model's semantic identity; models
/// without one keep their identity unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
#[non_exhaustive]
pub enum ObservationPart {
    /// `dim` raw state values.
    State {
        /// Number of state columns; resolution requires it to be positive.
        dim: usize,
    },
    /// One flattened image in CHW order.
    Pixels {
        /// Channel count, the outermost CHW axis; resolution requires it to be positive.
        channels: usize,
        /// Image rows, the middle CHW axis; resolution requires it to be positive.
        height: usize,
        /// Image columns, the innermost CHW axis; resolution requires it to be positive.
        width: usize,
    },
}

/// Select parameter initialization for a model-family build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Init {
    /// Burn's historical initializers and backend RNG behavior.
    Compat,
    /// Host-generated parameter values addressed by parameter path and flat index.
    Keyed(NoiseKey),
}

/// Identifies the source of a field's final resolution operation.
///
/// `Default` means no layer supplied a non-inherited operation. `Layer` contains the
/// zero-based index in the slice passed to the resolver; later non-inherited operations replace
/// earlier ones and their provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigOrigin {
    /// The field's resolver-defined starting value remains in effect.
    Default,
    /// A non-inherited operation from this zero-based configuration layer supplied the result.
    Layer(usize),
}

/// Describes the final operation recorded for a resolved configuration field.
///
/// `Default` indicates that every layer inherited. Other variants identify the last
/// non-inherited operation, even when `ResetDefault` or `Clear` leaves the field unset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldOperation {
    /// No layer changed the resolver's starting value.
    Default,
    /// A layer supplied a value with [`Field::Set`].
    Set,
    /// A layer applied [`Field::ResetDefault`].
    ResetDefault,
    /// A layer applied [`Field::Clear`], removing an optional value. Required fields reject it.
    Clear,
}

/// Provenance for one field processed by a configuration resolver.
///
/// An entry is recorded for every field reached on successful resolution, including fields
/// whose resolved value is unset. Its origin and operation describe the final layer operation,
/// or the resolver's starting value when all layers inherit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResolutionEntry {
    field: &'static str,
    operation: FieldOperation,
    origin: ConfigOrigin,
}

impl ResolutionEntry {
    pub(crate) fn new(
        field: &'static str,
        operation: FieldOperation,
        origin: ConfigOrigin,
    ) -> Self {
        Self {
            field,
            operation,
            origin,
        }
    }

    /// The resolver's name for this field.
    pub fn field(&self) -> &'static str {
        self.field
    }

    /// The final non-inherited operation, or [`FieldOperation::Default`] if none was applied.
    pub fn operation(&self) -> FieldOperation {
        self.operation
    }

    /// The source of the final operation; layer indices are zero-based.
    pub fn origin(&self) -> ConfigOrigin {
        self.origin
    }

    pub(crate) fn record(&mut self, operation: FieldOperation, origin: ConfigOrigin) {
        self.operation = operation;
        self.origin = origin;
    }
}

/// Provenance for the fields processed during a successful configuration resolution.
///
/// Entries follow the resolver's field declaration order. The report describes resolution
/// operations, not field values: a field can have an entry even when its value is unset.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResolutionReport {
    entries: Vec<ResolutionEntry>,
    defaults_version: &'static str,
}

impl ResolutionReport {
    /// Builds a provenance report with the defaults version used by its resolver.
    pub(crate) fn new(entries: Vec<ResolutionEntry>, defaults_version: &'static str) -> Self {
        Self {
            entries,
            defaults_version,
        }
    }

    /// The provenance of `field`, or `None` when the family declares no such field. A report
    /// holds one entry per declared field (at most twelve), in declaration order, so a scan is
    /// cheaper than any index.
    pub fn entry(&self, field: &str) -> Option<&ResolutionEntry> {
        self.entries.iter().find(|entry| entry.field == field)
    }

    /// The source of `field`'s final operation, or `None` if the report has no such field.
    pub fn origin(&self, field: &str) -> Option<ConfigOrigin> {
        self.entry(field).map(ResolutionEntry::origin)
    }

    /// The final operation for `field`, or `None` if the report has no such field.
    pub fn operation(&self, field: &str) -> Option<FieldOperation> {
        self.entry(field).map(ResolutionEntry::operation)
    }

    /// Every recorded field entry, in the family's declaration order.
    pub fn fields(&self) -> &[ResolutionEntry] {
        &self.entries
    }

    /// Version label for the defaults and resolution contract used to build this report.
    ///
    /// The label is supplied by the resolving configuration family. It identifies that
    /// family's defaults contract; it does not version this report's serialized form.
    pub const fn defaults_version(&self) -> &'static str {
        self.defaults_version
    }
}

/// What a `ResetDefault` or `Clear` operation leaves in a field, or that the field rejects it.
enum Outcome<T> {
    To(Option<T>),
    Reject,
}

/// Resolves fields for one family over an ordered slice of configuration layers.
///
/// Fields resolve one at a time in the family's declaration order. For each field, layers are
/// applied in slice order; each non-[`Field::Inherit`] operation replaces the value and its
/// provenance. An empty layer slice leaves each field at its resolver-defined starting value.
/// The first rejected operation, in field order and then layer order, is the error.
pub(crate) struct LayeredResolution<'a, L> {
    layers: &'a [L],
    entries: Vec<ResolutionEntry>,
}

impl<'a, L> LayeredResolution<'a, L> {
    pub(crate) fn new(layers: &'a [L]) -> Self {
        Self {
            layers,
            entries: Vec::new(),
        }
    }

    /// A required field with a built-in default: starts at and resets to `default`, and rejects
    /// `Clear`.
    pub(crate) fn with_default<T: Clone>(
        &mut self,
        field: &'static str,
        default: T,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<T, ConfigError> {
        self.defaulted(field, default, Outcome::Reject, select)
    }

    /// Resolve an optional field that starts at, resets to, and clears to `default`.
    pub(crate) fn optional<T: Clone>(
        &mut self,
        field: &'static str,
        default: T,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<T, ConfigError> {
        let clear = Outcome::To(Some(default.clone()));
        self.defaulted(field, default, clear, select)
    }

    /// A field that starts at and resets to `default`; `clear` is what `Clear` does.
    fn defaulted<T: Clone>(
        &mut self,
        field: &'static str,
        default: T,
        clear: Outcome<T>,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<T, ConfigError> {
        let reset = Outcome::To(Some(default.clone()));
        let resolved = self.resolve(field, Some(default.clone()), reset, clear, select)?;
        Ok(resolved.unwrap_or(default))
    }

    /// Resolve a field whose family derives a value when layers leave it unset.
    ///
    /// The field starts unset, `ResetDefault` unsets it again, and `Clear` is rejected because
    /// the derived value cannot be removed. `None` on success means the family should derive it
    /// after resolving the fields it depends on.
    pub(crate) fn derived<T: Clone>(
        &mut self,
        field: &'static str,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<Option<T>, ConfigError> {
        self.resolve(field, None, Outcome::To(None), Outcome::Reject, select)
    }

    /// The provenance of every field resolved so far, in resolution order.
    pub(crate) fn finish(self, defaults_version: &'static str) -> ResolutionReport {
        ResolutionReport::new(self.entries, defaults_version)
    }

    fn resolve<T: Clone>(
        &mut self,
        field: &'static str,
        start: Option<T>,
        reset: Outcome<T>,
        clear: Outcome<T>,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<Option<T>, ConfigError> {
        let mut value = start;
        let mut entry = ResolutionEntry::new(field, FieldOperation::Default, ConfigOrigin::Default);
        for (index, layer) in self.layers.iter().enumerate() {
            // Exhaustive inside the defining crate: a new `Field` variant fails to compile here.
            let (next, operation) = match select(layer) {
                Field::Inherit => continue,
                Field::Set(set) => (Some(set.clone()), FieldOperation::Set),
                Field::ResetDefault => match &reset {
                    Outcome::To(reset) => (reset.clone(), FieldOperation::ResetDefault),
                    Outcome::Reject => {
                        return Err(ConfigError::Invalid {
                            field,
                            reason: "no built-in default is defined",
                        });
                    }
                },
                Field::Clear => match &clear {
                    Outcome::To(cleared) => (cleared.clone(), FieldOperation::Clear),
                    Outcome::Reject => return Err(ConfigError::ClearRequired { field }),
                },
            };
            value = next;
            entry.record(operation, ConfigOrigin::Layer(index));
        }
        self.entries.push(entry);
        Ok(value)
    }
}

/// Validate an action schema shared by the model-family configuration resolvers.
pub(crate) fn validate_action_schema(
    action_schema: &ActionSchema,
    action_dim: usize,
    width_reason: &'static str,
) -> Result<(), ConfigError> {
    let width = action_schema.width();
    if width != action_dim {
        return Err(ConfigError::Invalid {
            field: "action_schema",
            reason: width_reason,
        });
    }

    let ActionSchema::Continuous {
        lower_bounds,
        upper_bounds,
        units,
        preprocessing,
    } = action_schema
    else {
        return Ok(());
    };

    // `width()` is the lower-bound length for continuous schemas. Check shape before scanning
    // bounds or trimming labels, as both family resolvers did before sharing this helper.
    let metadata_is_valid = upper_bounds.len() == action_dim
        && units.len() == action_dim
        && lower_bounds
            .iter()
            .zip(upper_bounds)
            .all(|(lower, upper)| lower.is_finite() && upper.is_finite() && lower <= upper)
        && units.iter().all(|unit| !unit.trim().is_empty())
        && !preprocessing.trim().is_empty();

    if !metadata_is_valid {
        return Err(ConfigError::Invalid {
            field: "action_schema",
            reason: "continuous schema bounds, units, and preprocessing must be valid",
        });
    }
    Ok(())
}

#[cfg(test)]
mod action_schema_tests {
    use super::Field;
    use crate::data::ActionSchema;
    use crate::error::ConfigError;

    fn resolve(schema: ActionSchema, n_actions: usize) -> Result<(), ConfigError> {
        let mut input = crate::dynamics::ConfigInput::new(4, n_actions);
        input.action_schema = Field::Set(schema);
        crate::dynamics::ConfigInput::resolve_layers(&[input]).map(|_| ())
    }

    fn continuous(
        lower_bounds: Vec<f32>,
        upper_bounds: Vec<f32>,
        units: &[&str],
        preprocessing: &str,
    ) -> ActionSchema {
        ActionSchema::Continuous {
            lower_bounds,
            upper_bounds,
            units: units.iter().map(|unit| (*unit).to_owned()).collect(),
            preprocessing: preprocessing.to_owned(),
        }
    }

    #[test]
    fn model_resolver_preserves_action_schema_validation() {
        let invalid = [
            continuous(vec![2.0], vec![1.0], &["m"], "identity"),
            continuous(vec![f32::NAN], vec![1.0], &["m"], "identity"),
            continuous(vec![f32::NEG_INFINITY], vec![1.0], &["m"], "identity"),
            continuous(vec![0.0], vec![f32::INFINITY], &["m"], "identity"),
            continuous(vec![0.0], vec![], &["m"], "identity"),
            continuous(vec![0.0], vec![1.0], &[], "identity"),
            continuous(vec![0.0], vec![1.0], &["\u{2003}"], "identity"),
            continuous(vec![0.0], vec![1.0], &["m"], " "),
        ];
        let reason = "continuous schema bounds, units, and preprocessing must be valid";
        let wrong_width = continuous(vec![f32::NAN, 0.0], vec![], &[], " ");

        assert_eq!(
            resolve(continuous(vec![-0.0], vec![0.0], &["m"], "identity"), 1),
            Ok(())
        );
        assert_eq!(
            resolve(ActionSchema::DiscreteOneHot { cardinality: 1 }, 1),
            Ok(())
        );
        for schema in &invalid {
            assert_eq!(
                resolve(schema.clone(), 1),
                Err(ConfigError::Invalid {
                    field: "action_schema",
                    reason,
                })
            );
        }
        assert_eq!(
            resolve(wrong_width.clone(), 1),
            Err(ConfigError::Invalid {
                field: "action_schema",
                reason: "schema width must equal n_actions",
            })
        );
    }
}

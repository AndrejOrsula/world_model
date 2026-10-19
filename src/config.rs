use crate::error::ConfigError;
use crate::internal::random::NoiseKey;

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Field<T> {
    #[default]
    Inherit,
    Set(T),
    ResetDefault,
    Clear,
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

/// Identifies where a resolved configuration value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigOrigin {
    Default,
    Layer(usize),
}

/// Describes the operation that supplied a resolved configuration value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldOperation {
    Default,
    Set,
    ResetDefault,
    /// Removed an optional value; required fields reject `Clear`.
    Clear,
}

/// Provenance for one resolved configuration field.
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

    pub fn field(&self) -> &'static str {
        self.field
    }

    pub fn operation(&self) -> FieldOperation {
        self.operation
    }

    pub fn origin(&self) -> ConfigOrigin {
        self.origin
    }

    pub(crate) fn record(&mut self, operation: FieldOperation, origin: ConfigOrigin) {
        self.operation = operation;
        self.origin = origin;
    }
}

/// Generic provenance report for a resolved configuration.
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
    /// holds one entry per declared field (at most eleven), in declaration order, so a scan is
    /// cheaper than any index.
    pub fn entry(&self, field: &str) -> Option<&ResolutionEntry> {
        self.entries.iter().find(|entry| entry.field == field)
    }

    pub fn origin(&self, field: &str) -> Option<ConfigOrigin> {
        self.entry(field).map(ResolutionEntry::origin)
    }

    pub fn operation(&self, field: &str) -> Option<FieldOperation> {
        self.entry(field).map(ResolutionEntry::operation)
    }

    /// Every entry, in the family's declaration order.
    pub fn fields(&self) -> &[ResolutionEntry] {
        &self.entries
    }

    pub const fn defaults_version(&self) -> &'static str {
        self.defaults_version
    }
}

/// What a `ResetDefault` or `Clear` operation leaves in a field, or that the field rejects it.
enum Outcome<T> {
    To(Option<T>),
    Reject,
}

/// One family's layered resolution: fields resolve one at a time in the family's declaration
/// order, and within a field the layers apply in order, each non-[`Field::Inherit`] operation
/// replacing the value and its provenance. Every family resolves through these rules; families
/// differ only in which rule each field declares, so an empty layer list simply leaves every
/// field at its start value. The first rejected operation, in field order and then layer order,
/// is the error.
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
        let resolved = self.resolve(
            field,
            Some(default.clone()),
            Outcome::To(Some(default.clone())),
            Outcome::Reject,
            select,
        )?;
        Ok(resolved.unwrap_or(default))
    }

    /// An optional field: starts at, resets to and clears to `default`.
    pub(crate) fn optional<T: Clone>(
        &mut self,
        field: &'static str,
        default: T,
        select: impl Fn(&L) -> &Field<T>,
    ) -> Result<T, ConfigError> {
        let resolved = self.resolve(
            field,
            Some(default.clone()),
            Outcome::To(Some(default.clone())),
            Outcome::To(Some(default.clone())),
            select,
        )?;
        Ok(resolved.unwrap_or(default))
    }

    /// A field the family derives when no layer sets it: starts unset, `ResetDefault` unsets it
    /// again, and `Clear` is rejected because the derived value cannot be removed.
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

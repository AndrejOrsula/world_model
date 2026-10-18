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

    pub fn origin(&self, field: &'static str) -> Option<ConfigOrigin> {
        self.entries
            .iter()
            .find(|entry| entry.field == field)
            .map(|entry| entry.origin)
    }

    pub fn operation(&self, field: &'static str) -> Option<FieldOperation> {
        self.entries
            .iter()
            .find(|entry| entry.field == field)
            .map(|entry| entry.operation)
    }

    pub fn fields(&self) -> &[ResolutionEntry] {
        &self.entries
    }

    pub const fn defaults_version(&self) -> &'static str {
        self.defaults_version
    }
}

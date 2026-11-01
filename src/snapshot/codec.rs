//! Shared strict snapshot wire DTOs and bounded payload validation.

use crate::error::SnapshotError;
use crate::snapshot::SnapshotLimits;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_MANIFEST_BYTES: usize = 64 * 1024;
const MAX_SAFE_TENSORS_HEADER: usize = 1024 * 1024;
pub(crate) const MAX_TENSOR_COUNT: usize = 100_000;
const MAX_TENSOR_RANK: usize = 8;
const MAX_TENSOR_ELEMENTS: usize = 256 * 1024 * 1024;
#[cfg(feature = "checkpoint")]
pub(crate) const MAX_JSON_EXACT_INTEGER: u64 = (1_u64 << 53) - 1;

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ActionSchemaV1 {
    DiscreteOneHot {
        cardinality: usize,
    },
    Continuous {
        lower_bounds: Vec<f32>,
        upper_bounds: Vec<f32>,
        units: Vec<String>,
        preprocessing: String,
    },
}

#[cfg(feature = "checkpoint")]
impl From<&crate::data::ActionSchema> for ActionSchemaV1 {
    fn from(schema: &crate::data::ActionSchema) -> Self {
        match schema {
            crate::data::ActionSchema::DiscreteOneHot { cardinality } => Self::DiscreteOneHot {
                cardinality: *cardinality,
            },
            crate::data::ActionSchema::Continuous {
                lower_bounds,
                upper_bounds,
                units,
                preprocessing,
            } => Self::Continuous {
                lower_bounds: lower_bounds.clone(),
                upper_bounds: upper_bounds.clone(),
                units: units.clone(),
                preprocessing: preprocessing.clone(),
            },
        }
    }
}

#[cfg(feature = "checkpoint")]
impl From<&ActionSchemaV1> for crate::data::ActionSchema {
    fn from(schema: &ActionSchemaV1) -> Self {
        match schema {
            ActionSchemaV1::DiscreteOneHot { cardinality } => Self::DiscreteOneHot {
                cardinality: *cardinality,
            },
            ActionSchemaV1::Continuous {
                lower_bounds,
                upper_bounds,
                units,
                preprocessing,
            } => Self::Continuous {
                lower_bounds: lower_bounds.clone(),
                upper_bounds: upper_bounds.clone(),
                units: units.clone(),
                preprocessing: preprocessing.clone(),
            },
        }
    }
}

/// Wire form of [`ObservationPart`](crate::config::ObservationPart), version 1:
/// `{"state":{"dim":D}}` or `{"pixels":{"channels":C,"height":H,"width":W}}`.
#[cfg(feature = "checkpoint")]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ObservationPartV1 {
    State {
        dim: usize,
    },
    Pixels {
        channels: usize,
        height: usize,
        width: usize,
    },
}

#[cfg(feature = "checkpoint")]
impl From<&crate::config::ObservationPart> for ObservationPartV1 {
    fn from(part: &crate::config::ObservationPart) -> Self {
        match *part {
            crate::config::ObservationPart::State { dim } => Self::State { dim },
            crate::config::ObservationPart::Pixels {
                channels,
                height,
                width,
            } => Self::Pixels {
                channels,
                height,
                width,
            },
        }
    }
}

#[cfg(feature = "checkpoint")]
impl From<&ObservationPartV1> for crate::config::ObservationPart {
    fn from(part: &ObservationPartV1) -> Self {
        match *part {
            ObservationPartV1::State { dim } => Self::State { dim },
            ObservationPartV1::Pixels {
                channels,
                height,
                width,
            } => Self::Pixels {
                channels,
                height,
                width,
            },
        }
    }
}

#[cfg(feature = "checkpoint")]
impl ObservationPartV1 {
    /// Every integer the part carries, for the JSON exact-integer check.
    pub(crate) fn integers(self) -> Vec<usize> {
        match self {
            Self::State { dim } => vec![dim],
            Self::Pixels {
                channels,
                height,
                width,
            } => vec![channels, height, width],
        }
    }
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ObservationV1 {
    pub(crate) dim: usize,
    pub(crate) dtype: String,
    pub(crate) preprocessing: String,
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ActionV1 {
    pub(crate) dim: usize,
    pub(crate) dtype: String,
    pub(crate) encoding: String,
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct WeightSpec {
    pub(crate) name: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: String,
}

#[cfg(feature = "checkpoint")]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Producer {
    pub(crate) package_version: String,
    pub(crate) burn_version: String,
    pub(crate) features: Vec<String>,
    pub(crate) backend_device: String,
}

#[cfg(feature = "checkpoint")]
pub(crate) struct ProducerInput {
    pub package_version: String,
    pub burn_version: String,
    pub features: Vec<String>,
    pub backend_device: String,
}

#[cfg(feature = "checkpoint")]
pub(crate) fn is_json_exact_integer(value: usize) -> bool {
    u64::try_from(value).is_ok_and(|value| value <= MAX_JSON_EXACT_INTEGER)
}

/// Deserialize a member that may be absent (`#[serde(default)]`) but, when present, must hold a
/// value: an explicit `null` is rejected.
#[cfg(feature = "checkpoint")]
pub(crate) fn present_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

#[cfg(feature = "checkpoint")]
pub(crate) fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[cfg(feature = "checkpoint")]
pub(crate) fn parse_json<T: DeserializeOwned>(text: &str) -> Result<T, SnapshotError> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let value = serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
        SnapshotError::JsonPath {
            path: error.path().to_string(),
            source: error.into_inner(),
        }
    })?;
    deserializer.end()?;
    Ok(value)
}

#[cfg(feature = "checkpoint")]
pub(crate) fn validate_manifest_size(text: &str) -> Result<(), SnapshotError> {
    if text.len() > MAX_MANIFEST_BYTES {
        return Err(SnapshotError::Limit {
            what: "manifest bytes",
        });
    }
    Ok(())
}

/// Parse and check a `SafeTensors` payload: size limits, header and data offsets, tensor shapes,
/// and finite F32 values. Returns its tensor specifications in payload order, any dtype.
#[cfg(feature = "checkpoint")]
pub(crate) fn validate_weights(
    bytes: &[u8],
    limits: SnapshotLimits,
) -> Result<Vec<WeightSpec>, SnapshotError> {
    if bytes.len() > limits.max_weights_bytes {
        return Err(SnapshotError::Limit {
            what: "weights bytes",
        });
    }
    if bytes.len() < 8 {
        return Err(SnapshotError::Weights {
            reason: "truncated header length",
        });
    }
    let header_len = usize::try_from(u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("header length is checked to contain 8 bytes"),
    ))
    .map_err(|_| SnapshotError::Limit {
        what: "header bytes",
    })?;
    if header_len > MAX_SAFE_TENSORS_HEADER || header_len > bytes.len() - 8 {
        return Err(SnapshotError::Limit {
            what: "header bytes",
        });
    }
    validate_data_offsets(&bytes[8..8 + header_len], bytes.len() - 8 - header_len)?;
    let parsed = parse_safetensors(bytes)?;
    let tensors = parsed.tensors();
    if tensors.len() > MAX_TENSOR_COUNT {
        return Err(SnapshotError::Limit {
            what: "tensor count",
        });
    }
    let mut specs = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        validate_tensor_shape(&name, tensor.shape())?;
        if tensor.dtype() == safetensors::Dtype::F32
            && tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .any(|bytes| !f32::from_le_bytes(*bytes).is_finite())
        {
            return Err(SnapshotError::Weights {
                reason: "non-finite tensor value",
            });
        }
        specs.push(WeightSpec {
            name,
            shape: tensor.shape().to_vec(),
            dtype: format!("{:?}", tensor.dtype()),
        });
    }
    Ok(specs)
}

/// Parse a `SafeTensors` payload; every payload parse goes through here.
#[cfg(feature = "checkpoint")]
fn parse_safetensors(bytes: &[u8]) -> Result<safetensors::SafeTensors<'_>, SnapshotError> {
    #[cfg(test)]
    WEIGHT_PARSES.with(|parses| parses.set(parses.get() + 1));
    safetensors::SafeTensors::deserialize(bytes).map_err(SnapshotError::SafeTensors)
}

#[cfg(all(test, feature = "checkpoint"))]
thread_local! {
    /// `SafeTensors` payload parses on this thread, so a test can count one save's.
    pub(crate) static WEIGHT_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rejects a tensor data offset past the payload before `safetensors` reads the header:
/// safetensors 0.8 adds the header length to the last end offset without an overflow check,
/// which panics where overflow checks are on. A header that does not parse is left to
/// `safetensors`, which reports it.
#[cfg(feature = "checkpoint")]
fn validate_data_offsets(header: &[u8], payload_len: usize) -> Result<(), SnapshotError> {
    let Ok(serde_json::Value::Object(entries)) = serde_json::from_slice(header) else {
        return Ok(());
    };
    let past_payload = |offset: &serde_json::Value| {
        offset
            .as_u64()
            .is_some_and(|offset| u64::try_from(payload_len).map_or(true, |len| offset > len))
    };
    let beyond = entries
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .filter_map(|(_, entry)| entry.get("data_offsets")?.as_array())
        .any(|offsets| offsets.iter().any(past_payload));
    if beyond {
        return Err(SnapshotError::Weights {
            reason: "tensor data offsets exceed the payload",
        });
    }
    Ok(())
}

#[cfg(feature = "checkpoint")]
fn validate_tensor_shape(name: &str, shape: &[usize]) -> Result<(), SnapshotError> {
    if shape.len() > MAX_TENSOR_RANK {
        return Err(SnapshotError::Limit {
            what: "tensor rank",
        });
    }
    if shape
        .iter()
        .any(|dimension| u64::try_from(*dimension).map_or(true, |value| value >= (1_u64 << 53)))
    {
        return Err(SnapshotError::Limit {
            what: "tensor dimension",
        });
    }
    let count = shape
        .iter()
        .try_fold(1usize, |n, dim| n.checked_mul(*dim))
        .ok_or(SnapshotError::Limit {
            what: "tensor elements",
        })?;
    if count > MAX_TENSOR_ELEMENTS {
        return Err(SnapshotError::Limit {
            what: "tensor elements",
        });
    }
    if name.is_empty() {
        return Err(SnapshotError::Weights {
            reason: "empty tensor name",
        });
    }
    Ok(())
}

/// The manifest's `weights` entry for checked payload `specs`: every tensor must be F32, and the
/// list is sorted by name.
#[cfg(feature = "checkpoint")]
pub(crate) fn f32_weight_specs(
    mut specs: Vec<WeightSpec>,
) -> Result<Vec<WeightSpec>, SnapshotError> {
    if specs.iter().any(|spec| spec.dtype != "F32") {
        return Err(SnapshotError::Weights {
            reason: "unsupported tensor dtype",
        });
    }
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(specs)
}

#[cfg(feature = "checkpoint")]
pub(crate) fn validate_hex(value: &str, len: usize) -> Result<(), SnapshotError> {
    if value.len() != len
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(SnapshotError::Manifest {
            reason: "hexadecimal value must be lowercase and fixed width".into(),
        });
    }
    Ok(())
}

#[cfg(feature = "checkpoint")]
pub(crate) fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
#[cfg(feature = "checkpoint")]
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

#[cfg(all(test, feature = "checkpoint"))]
mod tests {
    use super::{MAX_TENSOR_ELEMENTS, validate_tensor_shape};
    use crate::error::SnapshotError;

    /// the per-tensor element cap admits exactly 256 Mi elements, whatever the rank; the
    /// payload byte limit, not an element count, bounds the total (`SnapshotLimits`).
    #[test]
    fn tensor_element_cap_is_inclusive() {
        let side = 16 * 1024;
        assert_eq!(side * side, MAX_TENSOR_ELEMENTS);
        for shape in [
            [side, side].as_slice(),
            &[MAX_TENSOR_ELEMENTS],
            &[1, MAX_TENSOR_ELEMENTS],
        ] {
            assert!(
                validate_tensor_shape("at_cap", shape).is_ok(),
                "{shape:?} at the cap"
            );
        }
        for shape in [[side, side + 1].as_slice(), &[MAX_TENSOR_ELEMENTS + 1]] {
            assert!(
                matches!(
                    validate_tensor_shape("over", shape),
                    Err(SnapshotError::Limit {
                        what: "tensor elements"
                    })
                ),
                "{shape:?} over the cap"
            );
        }
    }
}

//! Generic Burn record inspection and identity conversion helpers.

#[cfg(feature = "training")]
use std::collections::BTreeMap;

#[cfg(feature = "training")]
use burn::tensor::Bytes;
#[cfg(feature = "training")]
use burn_pack::{Reader, Tensor, Writer};
use burn_store::{ModuleSnapshot, SafetensorsStoreError};

#[cfg(feature = "training")]
use crate::error::SnapshotError;

#[cfg(all(feature = "checkpoint", feature = "training"))]
pub(crate) fn inspect_optimizer_record(bytes: Bytes) -> Result<(bool, usize), SnapshotError> {
    let reader = Reader::from_bytes(bytes).map_err(SnapshotError::BurnPack)?;
    let has_metadata = !reader.metadata().is_empty();
    let has_scalars = !reader.scalars().is_empty();
    let tensors = reader.into_tensors().map_err(SnapshotError::BurnPack)?;
    let tensor_count = tensors.len();
    Ok((
        !has_metadata && !has_scalars && tensor_count == 0,
        tensor_count,
    ))
}

/// Rebind optimizer record parameter IDs to freshly loaded model IDs by module path.
/// The caller supplies the family-approved path-to-ID and path-to-shape maps.
#[cfg(all(feature = "checkpoint", feature = "training"))]
pub(crate) fn remap_optimizer_param_ids(
    bytes: Bytes,
    selected_ids: BTreeMap<String, u64>,
    parameter_shapes: &BTreeMap<String, Vec<usize>>,
) -> Result<(Bytes, usize), SnapshotError> {
    use std::collections::BTreeSet;

    let mut expected_ids = BTreeSet::new();
    if selected_ids
        .values()
        .any(|new_id| !expected_ids.insert(*new_id))
    {
        return Err(SnapshotError::Optimizer {
            reason: "restored model has duplicate trainable parameter IDs".into(),
        });
    }
    let reader = Reader::from_bytes(bytes).map_err(SnapshotError::BurnPack)?;
    let metadata = reader.metadata().clone();
    let scalars = reader.scalars().clone();
    let mut remap = BTreeMap::new();
    let mut ranks = BTreeMap::new();
    for (old_id, path) in &metadata {
        let old_id_value = old_id
            .parse::<u64>()
            .map_err(|_| SnapshotError::Optimizer {
                reason: "invalid optimizer parameter ID".into(),
            })?;
        let new_id = selected_ids
            .get(path)
            .copied()
            .ok_or_else(|| SnapshotError::Optimizer {
                reason: format!("optimizer parameter path {path:?} is absent from restored model"),
            })?;
        if remap.values().any(|mapped| *mapped == new_id) {
            return Err(SnapshotError::Optimizer {
                reason: format!("optimizer record has duplicate parameter path {path:?}"),
            });
        }
        remap.insert(old_id_value, new_id);
        if let Some(shape) = parameter_shapes.get(path) {
            ranks.insert(old_id_value, shape.len());
        }
    }
    if remap.len() != metadata.len() {
        return Err(SnapshotError::Optimizer {
            reason: "duplicate optimizer parameter ID".into(),
        });
    }
    if metadata.len() != selected_ids.len() {
        return Err(SnapshotError::Optimizer {
            reason: format!(
                "optimizer record contains {} parameter IDs; restored model has {} trainable parameters",
                metadata.len(),
                selected_ids.len()
            ),
        });
    }

    let mut tensors = Vec::new();
    for tensor in reader.into_tensors().map_err(SnapshotError::BurnPack)? {
        let (name, dtype, shape, old_id, data) =
            tensor.into_parts().map_err(SnapshotError::BurnPack)?;
        let old_id = old_id.ok_or_else(|| SnapshotError::Optimizer {
            reason: "optimizer tensor has no parameter ID".into(),
        })?;
        let path = metadata
            .get(&old_id.to_string())
            .ok_or_else(|| SnapshotError::Optimizer {
                reason: "optimizer tensor ID has no module path".into(),
            })?;
        let expected_shape =
            parameter_shapes
                .get(path)
                .ok_or_else(|| SnapshotError::Optimizer {
                    reason: format!(
                        "optimizer parameter path {path:?} is absent from restored model"
                    ),
                })?;
        if shape.as_slice() != expected_shape.as_slice() || format!("{dtype:?}") != "F32" {
            return Err(SnapshotError::Optimizer {
                reason: format!(
                    "optimizer moment for parameter path {path:?} has invalid shape or dtype"
                ),
            });
        }
        let new_id = remap
            .get(&old_id)
            .copied()
            .ok_or_else(|| SnapshotError::Optimizer {
                reason: "optimizer tensor ID has no module path".into(),
            })?;
        let suffix =
            name.strip_prefix(&format!("{old_id}."))
                .ok_or_else(|| SnapshotError::Optimizer {
                    reason: "optimizer tensor name does not match its parameter ID".into(),
                })?;
        tensors.push(Tensor::new(
            format!("{new_id}.{suffix}"),
            dtype,
            shape,
            Some(new_id),
            data,
        ));
    }
    let mut writer = Writer::new(tensors);
    for (old_id, path) in metadata {
        let old_id = old_id
            .parse::<u64>()
            .map_err(|_| SnapshotError::Optimizer {
                reason: "invalid optimizer parameter ID".into(),
            })?;
        let new_id = remap[&old_id];
        writer = writer.with_metadata(&new_id.to_string(), &path);
    }
    for (key, value) in scalars {
        let Some((old_id, suffix)) = key.split_once('.') else {
            writer = writer.with_scalar(&key, value);
            continue;
        };
        let Ok(old_id) = old_id.parse::<u64>() else {
            writer = writer.with_scalar(&key, value);
            continue;
        };
        let new_id = remap
            .get(&old_id)
            .copied()
            .ok_or_else(|| SnapshotError::Optimizer {
                reason: "optimizer scalar ID has no module path".into(),
            })?;
        // Burn rebuilds each parameter's optimizer state at the rank its `{id}.__rank` scalar
        // records and panics when that rank disagrees with the stored moments.
        if suffix == "__rank" && usize::try_from(value).ok() != ranks.get(&old_id).copied() {
            return Err(SnapshotError::Optimizer {
                reason: "optimizer rank scalar does not match its parameter's rank".into(),
            });
        }
        writer = writer.with_scalar(&format!("{new_id}.{suffix}"), value);
    }
    let remapped = writer.into_bytes().map_err(SnapshotError::BurnPack)?;
    Ok((remapped, selected_ids.len()))
}

#[cfg(feature = "checkpoint")]
pub(crate) fn save_weights<M>(module: &M) -> Result<Vec<u8>, SafetensorsStoreError>
where
    M: ModuleSnapshot,
{
    use burn_store::SafetensorsStore;

    let mut store = SafetensorsStore::from_bytes(None).clear_metadata();
    module.save_into(&mut store)?;
    store.get_bytes()
}

#[cfg(feature = "checkpoint")]
pub(crate) fn load_weights<M>(module: &mut M, bytes: Vec<u8>) -> Result<bool, SafetensorsStoreError>
where
    M: ModuleSnapshot,
{
    use burn_store::SafetensorsStore;

    let mut store = SafetensorsStore::from_bytes(Some(bytes));
    let applied = module.load_from(&mut store)?;
    Ok(applied.missing.is_empty() && applied.errors.is_empty() && applied.unused.is_empty())
}

use crate::error::DataError;

pub(crate) fn shape(
    field: &'static str,
    actual: Vec<usize>,
    expected: &[usize],
) -> Result<(), DataError> {
    if actual == expected {
        Ok(())
    } else {
        Err(DataError::Shape {
            field,
            expected: expected.to_vec(),
            actual,
        })
    }
}

pub(crate) fn finite(field: &'static str, values: &[f32]) -> Result<(), DataError> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        Err(DataError::NonFinite { field, index })
    } else {
        Ok(())
    }
}

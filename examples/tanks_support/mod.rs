//! Data loading, scoring, and training helpers for Cascaded Tanks.

use std::error::Error;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use sha2::{Digest, Sha256};
use world_model::data::{
    ActionSchema, BatchShape, PackedTargetBlock, TransitionDataInput, TransitionMetadata,
    ValidatedTransitionBatch,
};

pub const SOURCE_URL: &str =
    "https://data.4tu.nl/ndownloader/items/d4810b78-6cdd-48fe-8950-9bd601e5f47f/versions/1";
pub const SOURCE_SHA256: &str = "ef2388ed822f3aef4aa80d6b0f2b466dd80b361786b3eafc7a2957c31ea323a7";
pub const OFFICIAL_CSV_MAX_BYTES: u64 = 1024 * 1024;
pub const LICENSE: &str = "CC BY-SA 4.0";
pub const SAMPLE_PERIOD_SECONDS: f32 = 4.0;
pub const SAMPLE_COUNT: usize = 1024;
pub const FIT_END: usize = 768;
pub const ESTIMATION_END: usize = 768;
pub const HISTORY: usize = 50;
pub const TRAIN_HORIZON: usize = 64;
pub const WINDOW_TRANSITIONS: usize = HISTORY + TRAIN_HORIZON;
pub const TRAIN_WINDOW_COUNT: usize = FIT_END - WINDOW_TRANSITIONS;
pub const SELECTION_WARMUP: usize = 50;
pub const SELECTION_START: usize = FIT_END + SELECTION_WARMUP;
pub const SELECTION_END: usize = 1024;
pub const TEST_WARMUP: usize = 50;

#[derive(Clone, Debug)]
pub struct Record {
    /// Pump voltage in volts, one value per sample.
    pub input_v: Vec<f32>,
    /// Lower tank level in volts, one value per sample.
    pub level_v: Vec<f32>,
    pub source_file_sha256: String,
}

impl Record {
    /// Read the official version-1 CSV as its estimation and validation records.
    /// The digest is checked over the bounded raw file before decoding any field.
    pub fn read_official_csv(path: &Path) -> Result<(Self, Self), Box<dyn Error>> {
        let bytes = read_bounded(path, OFFICIAL_CSV_MAX_BYTES, "official CSV")?;
        parse_official_csv_pinned(&bytes, SOURCE_SHA256)
    }
}

/// Read at most `limit` bytes of `path`, refusing a longer file after reading one byte past the
/// limit, so an oversized input costs bounded memory and is never hashed or parsed.
fn read_bounded(path: &Path, limit: u64, what: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    crate::common::read_at_most(File::open(path)?, limit)?
        .ok_or_else(|| format!("{what} exceeds its {limit}-byte limit").into())
}

fn parse_official_csv_pinned(
    bytes: &[u8],
    expected_sha256: &str,
) -> Result<(Record, Record), Box<dyn Error>> {
    let source_file_sha256 = crate::common::hex(&Sha256::digest(bytes));
    if source_file_sha256 != expected_sha256 {
        return Err(format!(
            "official CSV source SHA-256 mismatch: expected {expected_sha256}, got {source_file_sha256}"
        )
        .into());
    }
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    let decoded = std::str::from_utf8(bytes)?;
    let normalized = decoded.replace("\r\n", "\n");
    if normalized.contains('\r') {
        return Err("official CSV contains a bare carriage return".into());
    }
    let mut lines = normalized.split('\n').collect::<Vec<_>>();
    if lines.last() == Some(&"") {
        lines.pop(); // one final line ending
    }
    if lines.last() == Some(&"") {
        lines.pop(); // one explicit trailing blank line
    }
    if lines.first() != Some(&"\"uEst\",\"uVal\",\"yEst\",\"yVal\",\"Ts\",") {
        return Err("official CSV header does not match the version-1 fixed header".into());
    }
    if lines.len() != SAMPLE_COUNT + 1 {
        return Err(format!(
            "expected {SAMPLE_COUNT} official CSV records, found {}",
            lines.len().saturating_sub(1)
        )
        .into());
    }
    let empty = || Record {
        input_v: Vec::with_capacity(SAMPLE_COUNT),
        level_v: Vec::with_capacity(SAMPLE_COUNT),
        source_file_sha256: source_file_sha256.clone(),
    };
    let (mut estimation, mut validation) = (empty(), empty());
    for (index, line) in lines.iter().skip(1).enumerate() {
        let fields = line.split(',').collect::<Vec<_>>();
        if !(4..=6).contains(&fields.len()) || (fields.len() == 6 && !fields[5].is_empty()) {
            return Err(format!("malformed official CSV row {}", index + 1).into());
        }
        estimation
            .input_v
            .push(parse_official_value(fields[0], "uEst", index + 1)?);
        validation
            .input_v
            .push(parse_official_value(fields[1], "uVal", index + 1)?);
        estimation
            .level_v
            .push(parse_official_value(fields[2], "yEst", index + 1)?);
        validation
            .level_v
            .push(parse_official_value(fields[3], "yVal", index + 1)?);
    }
    Ok((estimation, validation))
}

fn parse_official_value(value: &str, field: &str, row: usize) -> Result<f32, Box<dyn Error>> {
    let numeric = match (value.starts_with('"'), value.ends_with('"')) {
        (true, true) if value.len() >= 2 => {
            let inner = &value[1..value.len() - 1];
            if inner.contains('"') {
                return Err(format!("malformed quoted official CSV {field} at row {row}").into());
            }
            inner
        }
        (false, false) if !value.contains('"') => value,
        _ => return Err(format!("malformed quoted official CSV {field} at row {row}").into()),
    };
    let value = numeric.parse::<f64>()?;
    let narrowed = value as f32;
    if !value.is_finite() || !narrowed.is_finite() {
        return Err(format!("nonfinite official CSV {field} at row {row}").into());
    }
    if underflows(value, narrowed) {
        return Err(
            format!("nonzero official CSV {field} at row {row} underflows to zero as f32").into(),
        );
    }
    Ok(narrowed)
}

/// Whether a nonzero `wide` value became zero when narrowed to `f32`, silently changing a pinned
/// input; an exact zero of either sign stays accepted.
fn underflows(wide: f64, narrowed: f32) -> bool {
    wide != 0.0 && narrowed == 0.0
}

#[derive(Clone, Debug)]
pub struct Stats {
    pub input_mean: f32,
    pub input_scale: f32,
    pub level_mean: f32,
    pub level_scale: f32,
    pub action_schema: ActionSchema,
}

impl Stats {
    /// Statistics use only estimation samples 0..768.
    pub fn from_estimation(record: &Record) -> Result<Self, Box<dyn Error>> {
        let (input_mean, input_scale) = mean_scale(&record.input_v[..ESTIMATION_END]);
        let (level_mean, level_scale) = mean_scale(&record.level_v[..ESTIMATION_END]);
        if input_scale <= f32::EPSILON || level_scale <= f32::EPSILON {
            return Err("fit-only normalization scale is zero".into());
        }
        let normalized = record.input_v[..ESTIMATION_END]
            .iter()
            .map(|v| (*v - input_mean) / input_scale);
        let lower = normalized.clone().fold(f32::INFINITY, f32::min);
        let upper = normalized.fold(f32::NEG_INFINITY, f32::max);
        let action_schema = ActionSchema::Continuous {
            lower_bounds: vec![lower],
            upper_bounds: vec![upper],
            units: vec!["V (z-scored; source volts)".to_owned()],
            preprocessing: "zscore_estimation_samples_0_767_v1".to_owned(),
        };
        Ok(Self {
            input_mean,
            input_scale,
            level_mean,
            level_scale,
            action_schema,
        })
    }
    pub fn norm_input(&self, x: f32) -> f32 {
        (x - self.input_mean) / self.input_scale
    }
    pub fn norm_level(&self, y: f32) -> f32 {
        (y - self.level_mean) / self.level_scale
    }
    pub fn denorm_level(&self, y: f32) -> f32 {
        y * self.level_scale + self.level_mean
    }
}

pub fn training_batch(
    record: &Record,
    stats: &Stats,
    ignore_actions: bool,
    window_range: Range<usize>,
) -> Result<ValidatedTransitionBatch, Box<dyn Error>> {
    if window_range.start >= window_range.end || window_range.end > TRAIN_WINDOW_COUNT {
        return Err("training minibatch window range is empty or outside fit partition".into());
    }
    // Each window holds WINDOW_TRANSITIONS contiguous transitions, all with targets; each epoch
    // visits every fit-only window exactly once.
    let rows = WINDOW_TRANSITIONS;
    let batch_windows = window_range.len();
    let capacity = batch_windows
        .checked_mul(rows)
        .ok_or("training minibatch size overflow")?;
    let mut observations = Vec::with_capacity(capacity);
    let mut actions = Vec::with_capacity(capacity);
    let mut successors = Vec::with_capacity(capacity);
    for start in window_range {
        for offset in 0..rows {
            observations.push(stats.norm_level(record.level_v[start + offset]));
            actions.push(if ignore_actions {
                0.0
            } else {
                stats.norm_input(record.input_v[start + offset])
            });
            successors.push(stats.norm_level(record.level_v[start + offset + 1]));
        }
    }
    let packed_rows = capacity;
    let input = TransitionDataInput::new(
        BatchShape::new(batch_windows, rows, 1, 1),
        observations,
        actions,
        vec![true; packed_rows],
        Some(stats.action_schema.clone()),
        Some(PackedTargetBlock::new(
            (0..packed_rows).collect(),
            1,
            successors,
        )),
        None,
        None,
        None,
        TransitionMetadata::default(),
    );
    Ok(ValidatedTransitionBatch::try_from(input)?)
}

pub fn rmse(predicted: &[f32], expected: &[f32]) -> Result<f64, Box<dyn Error>> {
    let predicted = predicted
        .iter()
        .map(|value| f64::from(*value))
        .collect::<Vec<_>>();
    let expected = expected
        .iter()
        .map(|value| f64::from(*value))
        .collect::<Vec<_>>();
    Ok(world_model::metrics::root_mean_squared_error(
        &predicted, &expected,
    )?)
}

/// Least-squares ARX(4,4) with intercept, trained only on estimation samples
/// 0..767. Regressors use four prior levels and four prior pump voltages.
pub fn arx44(record: &Record) -> Result<[f64; 9], Box<dyn Error>> {
    let mut gram = [[0.0_f64; 9]; 9];
    let mut rhs = [0.0_f64; 9];
    for t in 4..ESTIMATION_END {
        let x = arx_features(&record.level_v, &record.input_v, t);
        let y = f64::from(record.level_v[t]);
        for i in 0..9 {
            rhs[i] += x[i] * y;
            for j in 0..9 {
                gram[i][j] += x[i] * x[j];
            }
        }
    }
    for col in 0..9 {
        let pivot = (col..9)
            .max_by(|a, b| gram[*a][col].abs().total_cmp(&gram[*b][col].abs()))
            .ok_or("ARX solve has no pivot")?;
        gram.swap(col, pivot);
        rhs.swap(col, pivot);
        let scale = gram[col][col];
        if scale.abs() < 1e-14 {
            return Err("ARX normal equations are singular".into());
        }
        for value in gram[col].iter_mut().skip(col) {
            *value /= scale;
        }
        rhs[col] /= scale;
        let pivot_row = gram[col];
        let pivot_rhs = rhs[col];
        for (row_index, (row, rhs_value)) in gram.iter_mut().zip(rhs.iter_mut()).enumerate() {
            if row_index == col {
                continue;
            }
            let factor = row[col];
            for (j, value) in row.iter_mut().enumerate().skip(col) {
                *value -= factor * pivot_row[j];
            }
            *rhs_value -= factor * pivot_rhs;
        }
    }
    Ok(rhs)
}

pub fn arx_score(
    record: &Record,
    coefficients: &[f64; 9],
    score_start: usize,
) -> Result<f64, Box<dyn Error>> {
    let mut levels = record.level_v.clone();
    for t in score_start..levels.len() {
        let x = arx_features(&levels, &record.input_v, t);
        levels[t] = x.iter().zip(coefficients).map(|(a, b)| a * b).sum::<f64>() as f32;
    }
    rmse(&levels[score_start..], &record.level_v[score_start..])
}

/// Feature order matches `arx44` coefficients: intercept, levels at lags 1–4,
/// then inputs at lags 1–4.
fn arx_features(levels: &[f32], inputs: &[f32], t: usize) -> [f64; 9] {
    let mut x = [0.0; 9];
    x[0] = 1.0;
    for lag in 1..=4 {
        x[lag] = f64::from(levels[t - lag]);
        x[4 + lag] = f64::from(inputs[t - lag]);
    }
    x
}

fn mean_scale(values: &[f32]) -> (f32, f32) {
    let mean = values.iter().map(|v| f64::from(*v)).sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
    (mean as f32, variance.sqrt() as f32)
}

#[cfg(test)]
mod csv_tests {
    use super::*;

    fn fixture(newline: &str, suffix: &str) -> Vec<u8> {
        let mut text = String::from("\"uEst\",\"uVal\",\"yEst\",\"yVal\",\"Ts\",\n");
        for index in 0..SAMPLE_COUNT {
            text.push_str(&format!(
                "{index}.75,{index}.5,{index}.125,{}.25,anything,\n",
                index + 1
            ));
        }
        text = text.replace('\n', newline);
        text.push_str(suffix);
        text.into_bytes()
    }

    fn parse_fixture(bytes: &[u8]) -> Result<Record, Box<dyn Error>> {
        let digest = crate::common::hex(&Sha256::digest(bytes));
        parse_official_csv_pinned(bytes, &digest).map(|(_, validation)| validation)
    }

    #[test]
    fn accepts_fixed_rows_bom_crlf_and_one_blank_final_line() {
        let mut bytes = vec![0xef, 0xbb, 0xbf];
        bytes.extend(fixture("\r\n", "\r\n").into_iter());
        let record = parse_fixture(&bytes).expect("valid fixture");
        assert_eq!(record.input_v.len(), SAMPLE_COUNT);
        assert_eq!(record.level_v.len(), SAMPLE_COUNT);
        assert_eq!(record.input_v[7], 7.5);
        assert_eq!(record.level_v[7], 8.25);
        let digest = crate::common::hex(&Sha256::digest(&bytes));
        let (estimation, _) = parse_official_csv_pinned(&bytes, &digest).expect("valid fixture");
        assert_eq!(estimation.input_v[7], 7.75);
        assert_eq!(estimation.level_v[7], 7.125);

        let rows_without_placeholder = String::from_utf8(fixture("\n", ""))
            .expect("ASCII fixture")
            .replace(",anything,\n", ",anything\n")
            .into_bytes();
        let record = parse_fixture(&rows_without_placeholder).expect("five named row cells");
        assert_eq!(record.input_v[7], 7.5);

        let rows_without_ts = String::from_utf8(fixture("\n", ""))
            .expect("ASCII fixture")
            .replace(",anything,", "")
            .into_bytes();
        let record = parse_fixture(&rows_without_ts).expect("four required named row cells");
        assert_eq!(record.level_v[7], 8.25);

        let quoted_values = String::from_utf8(fixture("\n", ""))
            .expect("ASCII fixture")
            .replace(",0.5,", ",\"0.5\",")
            .replace(",1.25,", ",\"1.25\",");
        let record = parse_fixture(quoted_values.as_bytes()).expect("quoted numeric cells");
        assert_eq!(record.input_v[0], 0.5);
        assert_eq!(record.level_v[0], 1.25);
    }

    #[test]
    fn rejects_bad_digest_before_decoding() {
        let error = parse_official_csv_pinned(&[0xff], &"0".repeat(64))
            .expect_err("digest mismatch precedes UTF-8 decoding");
        assert!(error.to_string().contains("SHA-256 mismatch"));
    }

    #[test]
    fn rejects_wrong_header_row_count_and_incomplete_rows() {
        let good = fixture("\n", "");
        let good_text = String::from_utf8(good.clone()).expect("ASCII fixture");
        let wrong_header = good_text
            .replacen("\"uEst\",\"uVal\"", "\"uEst\",\"bad\"", 1)
            .into_bytes();
        assert!(
            parse_official_csv_pinned(
                &wrong_header,
                &crate::common::hex(&Sha256::digest(&wrong_header)),
            )
            .is_err()
        );

        let fewer = good_text
            .lines()
            .take(SAMPLE_COUNT)
            .collect::<Vec<_>>()
            .join("\n")
            .into_bytes();
        assert!(
            parse_official_csv_pinned(&fewer, &crate::common::hex(&Sha256::digest(&fewer)))
                .is_err()
        );

        let incomplete = good_text
            .replacen("0.75,0.5,0.125,1.25,anything,", "0.75,0.5,anything,", 1)
            .into_bytes();
        assert!(
            parse_official_csv_pinned(
                &incomplete,
                &crate::common::hex(&Sha256::digest(&incomplete)),
            )
            .is_err()
        );

        for malformed_row in [
            "0.75,0.5,0.125,1.25,anything,extra",
            "0.75,0.5,0.125,1.25,anything,,extra",
        ] {
            let malformed = good_text
                .replacen("0.75,0.5,0.125,1.25,anything,", malformed_row, 1)
                .into_bytes();
            assert!(
                parse_official_csv_pinned(
                    &malformed,
                    &crate::common::hex(&Sha256::digest(&malformed)),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn rejects_nonfinite_and_f32_overflow_in_scored_fields() {
        for bad in ["NaN", "1e100"] {
            let good = fixture("\n", "");
            let needle = "0.75,0.5,0.125,1.25,anything,";
            let replacement = format!("0.75,{bad},0.125,1.25,anything,");
            let malformed = String::from_utf8(good.clone())
                .expect("ASCII fixture")
                .replacen(needle, &replacement, 1)
                .into_bytes();
            assert!(
                parse_official_csv_pinned(
                    &malformed,
                    &crate::common::hex(&Sha256::digest(&malformed)),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn rejects_nonzero_values_that_underflow_to_f32_zero_and_keeps_zero() {
        let row = "0.75,0.5,0.125,1.25,anything,";
        for (field, column) in [("uVal", 1), ("yVal", 3)] {
            for bad in ["1e-300", "-1e-300"] {
                let mut cells = row.split(',').collect::<Vec<_>>();
                cells[column] = bad;
                let bytes = String::from_utf8(fixture("\n", ""))
                    .expect("ASCII fixture")
                    .replacen(row, &cells.join(","), 1)
                    .into_bytes();
                let error = parse_fixture(&bytes)
                    .map(|_| ())
                    .expect_err("a nonzero value that narrows to 0.0 is refused");
                assert_eq!(
                    error.to_string(),
                    format!("nonzero official CSV {field} at row 1 underflows to zero as f32")
                );
            }
            for zero in ["0", "0.0", "-0.0", "\"0e0\""] {
                let mut cells = row.split(',').collect::<Vec<_>>();
                cells[column] = zero;
                let bytes = String::from_utf8(fixture("\n", ""))
                    .expect("ASCII fixture")
                    .replacen(row, &cells.join(","), 1)
                    .into_bytes();
                let record = parse_fixture(&bytes).expect("an exact zero stays accepted");
                let value = if column == 1 {
                    record.input_v[0]
                } else {
                    record.level_v[0]
                };
                assert_eq!(value, 0.0);
            }
        }
    }

    #[test]
    fn rejects_malformed_quoted_numeric_cells() {
        for (bad, expected) in [("\"0.5", "0.5"), ("0.5\"", "0.5")] {
            let bytes = String::from_utf8(fixture("\n", ""))
                .expect("ASCII fixture")
                .replacen(",0.5,", &format!(",{bad},"), 1)
                .into_bytes();
            assert!(
                parse_official_csv_pinned(&bytes, &crate::common::hex(&Sha256::digest(&bytes)),)
                    .is_err(),
                "malformed token {bad} should reject; valid token is {expected}"
            );
        }
    }
}

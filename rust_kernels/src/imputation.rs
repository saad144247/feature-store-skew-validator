use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImputationError {
    #[error("unsupported imputation strategy: {0}")]
    UnsupportedStrategy(String),
    #[error("input array is empty and strategy requires non-empty data")]
    EmptyInput,
    #[error("invalid constant value: non-finite float")]
    NonFiniteConstant,
}

impl From<ImputationError> for PyErr {
    fn from(err: ImputationError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

pub fn impute_f64_slice(
    values: &[f64],
    strategy: &str,
    constant: f64,
) -> Result<Vec<f64>, ImputationError> {
    match strategy {
        "constant" => {
            if !constant.is_finite() {
                return Err(ImputationError::NonFiniteConstant);
            }
            Ok(values
                .iter()
                .map(|&v| if v.is_nan() { constant } else { v })
                .collect())
        }
        "mean" => {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for &v in values {
                if !v.is_nan() {
                    sum += v;
                    count += 1;
                }
            }
            if count == 0 {
                return Err(ImputationError::EmptyInput);
            }
            let mean_val = sum / (count as f64);
            Ok(values
                .iter()
                .map(|&v| if v.is_nan() { mean_val } else { v })
                .collect())
        }
        "median" => {
            let mut finite_vals: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
            if finite_vals.is_empty() {
                return Err(ImputationError::EmptyInput);
            }
            finite_vals.sort_by(|a, b| a.total_cmp(b));
            let n = finite_vals.len();
            let median_val = if n % 2 == 1 {
                finite_vals[n / 2]
            } else {
                0.5 * (finite_vals[(n / 2) - 1] + finite_vals[n / 2])
            };
            Ok(values
                .iter()
                .map(|&v| if v.is_nan() { median_val } else { v })
                .collect())
        }
        "forward_fill" => {
            let mut last_valid: Option<f64> = None;
            let mut out = Vec::with_capacity(values.len());
            for &v in values {
                if !v.is_nan() {
                    last_valid = Some(v);
                    out.push(v);
                } else {
                    out.push(last_valid.unwrap_or(constant));
                }
            }
            Ok(out)
        }
        "backward_fill" => {
            let mut next_valid: Option<f64> = None;
            let mut out = vec![0.0_f64; values.len()];
            for idx in (0..values.len()).rev() {
                let v = values[idx];
                if !v.is_nan() {
                    next_valid = Some(v);
                    out[idx] = v;
                } else {
                    out[idx] = next_valid.unwrap_or(constant);
                }
            }
            Ok(out)
        }
        other => Err(ImputationError::UnsupportedStrategy(other.to_string())),
    }
}

pub fn impute_strings_slice(
    values: &[Option<String>],
    strategy: &str,
    fill_value: &str,
) -> Result<Vec<String>, ImputationError> {
    match strategy {
        "constant" => Ok(values
            .iter()
            .map(|opt| match opt {
                Some(s) if !s.is_empty() => s.clone(),
                _ => fill_value.to_string(),
            })
            .collect()),
        "mode" => {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for opt in values {
                if let Some(s) = opt {
                    if !s.is_empty() {
                        *counts.entry(s.clone()).or_insert(0) += 1;
                    }
                }
            }
            if counts.is_empty() {
                return Err(ImputationError::EmptyInput);
            }
            let mut best_val = String::new();
            let mut best_count = 0_usize;
            for (val, cnt) in counts {
                if cnt > best_count {
                    best_count = cnt;
                    best_val = val;
                }
            }
            Ok(values
                .iter()
                .map(|opt| match opt {
                    Some(s) if !s.is_empty() => s.clone(),
                    _ => best_val.clone(),
                })
                .collect())
        }
        other => Err(ImputationError::UnsupportedStrategy(other.to_string())),
    }
}

#[pyfunction]
#[pyo3(signature = (values, strategy="mean", constant=0.0))]
pub fn impute_numeric<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    strategy: &str,
    constant: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = values.as_slice()?;
    let imputed = impute_f64_slice(slice, strategy, constant)?;
    Ok(PyArray1::from_vec_bound(py, imputed))
}

#[pyfunction]
#[pyo3(signature = (values, strategy="constant", fill_value="MISSING"))]
pub fn impute_categorical(
    values: Vec<Option<String>>,
    strategy: &str,
    fill_value: &str,
) -> PyResult<Vec<String>> {
    let imputed = impute_strings_slice(&values, strategy, fill_value)?;
    Ok(imputed)
}
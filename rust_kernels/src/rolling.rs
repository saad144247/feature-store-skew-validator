use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use std::collections::VecDeque;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RollingError {
    #[error("window size must be greater than 0, got {0}")]
    InvalidWindow(usize),
    #[error("mismatched lengths between timestamps ({ts_len}) and values ({val_len})")]
    LengthMismatch { ts_len: usize, val_len: usize },
    #[error("unsupported rolling aggregation: {0}")]
    UnsupportedAggregation(String),
    #[error("time window seconds must be greater than 0, got {0}")]
    InvalidTimeWindow(i64),
}

impl From<RollingError> for PyErr {
    fn from(err: RollingError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

fn aggregate_window(window_vals: &[f64], agg: &str) -> Result<f64, RollingError> {
    let finite: Vec<f64> = window_vals.iter().copied().filter(|v| !v.is_nan()).collect();
    if finite.is_empty() {
        return Ok(f64::NAN);
    }
    match agg {
        "mean" => {
            let sum: f64 = finite.iter().sum();
            Ok(sum / (finite.len() as f64))
        }
        "sum" => Ok(finite.iter().sum()),
        "min" => Ok(finite
            .iter()
            .copied()
            .reduce(|a, b| a.total_cmp(&b).then(std::cmp::Ordering::Equal).min_by(a, b))
            .unwrap_or(f64::NAN)),
        "max" => Ok(finite
            .iter()
            .copied()
            .reduce(|a, b| a.total_cmp(&b).then(std::cmp::Ordering::Equal).max_by(a, b))
            .unwrap_or(f64::NAN)),
        "count" => Ok(finite.len() as f64),
        "std" => {
            if finite.len() <= 1 {
                return Ok(0.0);
            }
            let mean = finite.iter().sum::<f64>() / (finite.len() as f64);
            let variance = finite
                .iter()
                .map(|v| {
                    let diff = v - mean;
                    diff * diff
                })
                .sum::<f64>()
                / (finite.len() as f64);
            Ok(variance.sqrt())
        }
        other => Err(RollingError::UnsupportedAggregation(other.to_string())),
    }
}

trait OrdExt {
    fn min_by(self, other: Self) -> Self;
    fn max_by(self, other: Self) -> Self;
}

impl OrdExt for f64 {
    fn min_by(self, other: Self) -> Self {
        if self.total_cmp(&other).is_le() {
            self
        } else {
            other
        }
    }

    fn max_by(self, other: Self) -> Self {
        if self.total_cmp(&other).is_ge() {
            self
        } else {
            other
        }
    }
}

pub fn rolling_count_window_f64(
    values: &[f64],
    window: usize,
    agg: &str,
) -> Result<Vec<f64>, RollingError> {
    if window == 0 {
        return Err(RollingError::InvalidWindow(window));
    }
    aggregate_window(&[], agg)?;
    let mut out = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let start = i.saturating_sub(window - 1);
        let val = aggregate_window(&values[start..=i], agg)?;
        out.push(val);
    }
    Ok(out)
}

pub fn rolling_time_window_f64(
    timestamps_sec: &[i64],
    values: &[f64],
    window_seconds: i64,
    agg: &str,
) -> Result<Vec<f64>, RollingError> {
    if timestamps_sec.len() != values.len() {
        return Err(RollingError::LengthMismatch {
            ts_len: timestamps_sec.len(),
            val_len: values.len(),
        });
    }
    if window_seconds <= 0 {
        return Err(RollingError::InvalidTimeWindow(window_seconds));
    }
    aggregate_window(&[], agg)?;

    let mut deque: VecDeque<(i64, f64)> = VecDeque::new();
    let mut out = Vec::with_capacity(values.len());

    for i in 0..values.len() {
        let ts = timestamps_sec[i];
        let val = values[i];
        deque.push_back((ts, val));

        let cutoff = ts - window_seconds;
        while let Some(&(front_ts, _)) = deque.front() {
            if front_ts < cutoff {
                deque.pop_front();
            } else {
                break;
            }
        }

        let win_vals: Vec<f64> = deque.iter().map(|(_, v)| *v).collect();
        let agg_val = aggregate_window(&win_vals, agg)?;
        out.push(agg_val);
    }

    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (values, window, agg="mean"))]
pub fn rolling_agg<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    window: usize,
    agg: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = values.as_slice()?;
    let res = rolling_count_window_f64(slice, window, agg)?;
    Ok(PyArray1::from_vec_bound(py, res))
}

#[pyfunction]
#[pyo3(signature = (timestamps_sec, values, window_seconds, agg="mean"))]
pub fn rolling_time_agg<'py>(
    py: Python<'py>,
    timestamps_sec: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    window_seconds: i64,
    agg: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ts_slice = timestamps_sec.as_slice()?;
    let val_slice = values.as_slice()?;
    let res = rolling_time_window_f64(ts_slice, val_slice, window_seconds, agg)?;
    Ok(PyArray1::from_vec_bound(py, res))
}
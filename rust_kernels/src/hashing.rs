use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HashingError {
    #[error("num_buckets must be greater than 0, got {0}")]
    InvalidBuckets(usize),
}

impl From<HashingError> for PyErr {
    fn from(err: HashingError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

/// Deterministic 64-bit FNV-1a hash seeded with a 64-bit seed.
#[inline]
pub fn fnv1a_64_seeded(input: &str, seed: u64) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for byte in input.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^= hash >> 33;
    hash
}

pub fn hash_category_scalar(value: Option<&str>, num_buckets: usize, seed: u64) -> Result<i64, HashingError> {
    if num_buckets == 0 {
        return Err(HashingError::InvalidBuckets(num_buckets));
    }
    let normalized = match value {
        Some(v) if !v.trim().is_empty() => v.trim().to_ascii_lowercase(),
        _ => "__missing__".to_string(),
    };
    let h = fnv1a_64_seeded(&normalized, seed);
    Ok((h % (num_buckets as u64)) as i64)
}

pub fn hash_categories_vec(
    values: &[Option<String>],
    num_buckets: usize,
    seed: u64,
) -> Result<Vec<i64>, HashingError> {
    if num_buckets == 0 {
        return Err(HashingError::InvalidBuckets(num_buckets));
    }
    let mut out = Vec::with_capacity(values.len());
    for item in values {
        let bucket = hash_category_scalar(item.as_deref(), num_buckets, seed)?;
        out.push(bucket);
    }
    Ok(out)
}

pub fn hash_feature_cross_vec(
    left_values: &[Option<String>],
    right_values: &[Option<String>],
    num_buckets: usize,
    seed: u64,
) -> Result<Vec<i64>, HashingError> {
    if num_buckets == 0 {
        return Err(HashingError::InvalidBuckets(num_buckets));
    }
    let max_len = left_values.len().max(right_values.len());
    let mut out = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let l = left_values
            .get(i)
            .and_then(|o| o.as_deref())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "__missing__".to_string());
        let r = right_values
            .get(i)
            .and_then(|o| o.as_deref())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "__missing__".to_string());
        let crossed = format!("{l}__x__{r}");
        let h = fnv1a_64_seeded(&crossed, seed);
        out.push((h % (num_buckets as u64)) as i64);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (value, num_buckets=1024, seed=42))]
pub fn hash_category_one(value: Option<&str>, num_buckets: usize, seed: u64) -> PyResult<i64> {
    Ok(hash_category_scalar(value, num_buckets, seed)?)
}

#[pyfunction]
#[pyo3(signature = (values, num_buckets=1024, seed=42))]
pub fn hash_categories<'py>(
    py: Python<'py>,
    values: Vec<Option<String>>,
    num_buckets: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let buckets = hash_categories_vec(&values, num_buckets, seed)?;
    Ok(PyArray1::from_vec_bound(py, buckets))
}

#[pyfunction]
#[pyo3(signature = (left_values, right_values, num_buckets=1024, seed=42))]
pub fn hash_feature_cross<'py>(
    py: Python<'py>,
    left_values: Vec<Option<String>>,
    right_values: Vec<Option<String>>,
    num_buckets: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let buckets = hash_feature_cross_vec(&left_values, &right_values, num_buckets, seed)?;
    Ok(PyArray1::from_vec_bound(py, buckets))
}
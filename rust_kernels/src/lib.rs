use pyo3::prelude::*;

pub mod hashing;
pub mod imputation;
pub mod rolling;

#[pymodule]
fn _rust_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(imputation::impute_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(imputation::impute_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(rolling::rolling_agg, m)?)?;
    m.add_function(wrap_pyfunction!(rolling::rolling_time_agg, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_category_one, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_categories, m)?)?;
    m.add_function(wrap_pyfunction!(hashing::hash_feature_cross, m)?)?;
    Ok(())
}
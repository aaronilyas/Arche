use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    arche_core::version()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}

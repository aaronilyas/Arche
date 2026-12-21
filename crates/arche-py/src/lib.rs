//! Thin PyO3 native extension module (`arche._native`) exposing `arche-core` functions to Python.
//! Inputs: `Bound<'_, PyModule>` for module init and `()` for `version`; outputs: `PyResult<()>` and `&'static str`.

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

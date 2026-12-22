//! Thin PyO3 native extension module (`arche._native`) exposing `arche-core` functions to Python.
//! Inputs: `.arc` source `str` or `list[str]`; outputs: `VerificationReport`s as plain `dict`s, and the version `str`.

mod parallel;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Return the version of the native kernel.
#[pyfunction]
fn version() -> &'static str {
    arche_core::version()
}

/// Parse and statically check one `.arc` program, given as a `str`.
///
/// Returns the verification report as a dict with the keys `status` ("Verified", "Conditional" or
/// "Rejected"), `diagnostics`, `metrics`, `obligations`, `conservation`, and `system_equations`. An invalid program is
/// reported in `diagnostics`, never raised. The GIL is released while checking.
#[pyfunction]
fn verify(py: Python<'_>, source: String) -> PyResult<Bound<'_, PyAny>> {
    let report = py.allow_threads(|| report_json(&source));
    JsonLoader::new(py)?.load(report)
}

/// Parse and statically check a `list[str]` of `.arc` programs in parallel.
///
/// Returns one report per program, in input order, each equal to `verify(source)`. The GIL is released
/// while checking.
#[pyfunction]
fn verify_batch(py: Python<'_>, sources: Vec<String>) -> PyResult<Vec<Bound<'_, PyAny>>> {
    let reports = py.allow_threads(|| parallel::map_ordered(&sources, |s| report_json(s)));
    // Loading one JSON array would be slightly faster but would hold the GIL for the whole batch.
    let loader = JsonLoader::new(py)?;
    reports.into_iter().map(|r| loader.load(r)).collect()
}

/// Verifies `source` and serialises the report; needs no GIL.
fn report_json(source: &str) -> serde_json::Result<String> {
    serde_json::to_string(&arche_core::verify_source(source))
}

/// Python's `json.loads`, looked up once per call into this module.
struct JsonLoader<'py>(Bound<'py, PyAny>);

impl<'py> JsonLoader<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        py.import("json")?.getattr("loads").map(Self)
    }

    /// Builds the Python object for a serialised report, raising `RuntimeError` if serialising failed.
    fn load(&self, report: serde_json::Result<String>) -> PyResult<Bound<'py, PyAny>> {
        let text = report.map_err(|error| {
            PyRuntimeError::new_err(format!("cannot serialise verification report: {error}"))
        })?;
        self.0.call1((text,))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(verify_batch, m)?)?;
    Ok(())
}

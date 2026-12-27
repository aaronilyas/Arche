//! Thin PyO3 native extension module (`arche._native`) exposing `arche-core` functions to Python.
//! Inputs: `.arc` source `str` or `list[str]`, search paths, run inputs; outputs: `VerificationReport`s and `RunOutcome`s as plain `dict`s.

mod parallel;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// Return the version of the native kernel.
#[pyfunction]
fn version() -> &'static str {
    arche_core::version()
}

/// Parse and statically check one `.arc` program, given as a `str`.
///
/// Returns the verification report as a dict with the keys `status` ("Verified", "Conditional" or
/// "Rejected"), `diagnostics`, `metrics`, `obligations`, `conservation`, `diagram_wires`,
/// `system_equations`, and `reaction_networks`. An invalid program is reported in `diagnostics`, never raised. Imported modules
/// are looked up in `search_paths`, in order, and then in the bundled standard library. The GIL is
/// released while checking.
#[pyfunction]
#[pyo3(signature = (source, search_paths=None))]
fn verify(
    py: Python<'_>,
    source: String,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let report = py.allow_threads(|| report_json(&source, &roots));
    JsonLoader::new(py)?.load(report)
}

/// Parse and statically check a `list[str]` of `.arc` programs in parallel.
///
/// Returns one report per program, in input order, each equal to `verify(source, search_paths)`. The GIL is
/// released while checking.
#[pyfunction]
#[pyo3(signature = (sources, search_paths=None))]
fn verify_batch(
    py: Python<'_>,
    sources: Vec<String>,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    // Join serialized reports while the GIL is released so Python parses the batch in one call.
    let batch: serde_json::Result<String> = py.allow_threads(|| {
        let reports = parallel::map_ordered(&sources, |s| report_json(s, &roots));
        let mut joined = String::from("[");
        for (index, report) in reports.into_iter().enumerate() {
            if index > 0 {
                joined.push(',');
            }
            joined.push_str(&report?);
        }
        joined.push(']');
        Ok(joined)
    });
    JsonLoader::new(py)?.load(batch)
}

/// Verify a program and call its function `entry` with `inputs`, a dict by parameter name.
///
/// An input is a number, a list of numbers, a list of rows, or a bool. It is dimensionless unless given as
/// `{"value": ..., "unit": "m/s"}`; the `value` of an earlier outcome can be passed on as it is. Returns a dict with
/// `value`, itself a dict with `kind`, `value` in SI base units and `dimension`, and with `diagnostics`. `value` is
/// None if and only if there are diagnostics; errors in the program, its inputs or its run are never raised. The GIL is
/// released while running.
#[pyfunction]
#[pyo3(signature = (source, entry, inputs=None, search_paths=None))]
fn run<'py>(
    py: Python<'py>,
    source: String,
    entry: String,
    inputs: Option<Bound<'py, PyAny>>,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'py, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let serialized = match inputs {
        Some(inputs) => dump_inputs(py, inputs)?,
        None => Ok("{}".to_owned()),
    };
    let outcome = py.allow_threads(|| {
        let outcome = match serialized {
            Ok(inputs) => match arche_core::parse_inputs(&inputs) {
                Ok(inputs) => arche_core::run_function(&source, &entry, &inputs, &roots),
                Err(errors) => arche_core::RunOutcome::failed(errors),
            },
            Err(reason) => arche_core::RunOutcome::failed(vec![
                arche_core::ArcheError::RuntimeFailed {
                    expression: "inputs".to_owned(),
                    reason,
                },
            ]),
        };
        serde_json::to_string(&outcome)
    });
    JsonLoader::new(py)?.load(outcome)
}

/// Serialises Python `inputs` with `allow_nan=False`, converting `ValueError`/`TypeError` into a reason string.
fn dump_inputs<'py>(
    py: Python<'py>,
    inputs: Bound<'py, PyAny>,
) -> PyResult<Result<String, String>> {
    let dumps = py.import("json")?.getattr("dumps")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("allow_nan", false)?;
    match dumps.call((inputs,), Some(&kwargs)) {
        Ok(dumped) => Ok(Ok(dumped.extract()?)),
        Err(error)
            if error.is_instance_of::<PyValueError>(py)
                || error.is_instance_of::<PyTypeError>(py) =>
        {
            Ok(Err(error.value(py).to_string()))
        }
        Err(error) => Err(error),
    }
}

/// The given search paths, followed by the bundled standard library.
fn search_roots(py: Python<'_>, paths: Option<Vec<PathBuf>>) -> PyResult<Vec<PathBuf>> {
    let mut roots = paths.unwrap_or_default();
    roots.push(py.import("arche.library")?.getattr("STDLIB")?.extract()?);
    Ok(roots)
}

/// Verifies `source` and serialises the report; needs no GIL.
fn report_json(source: &str, search_paths: &[PathBuf]) -> serde_json::Result<String> {
    serde_json::to_string(&arche_core::verify_source_with_paths(source, search_paths))
}

/// Python's `json.loads`, looked up once per call into this module.
struct JsonLoader<'py>(Bound<'py, PyAny>);

impl<'py> JsonLoader<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        py.import("json")?.getattr("loads").map(Self)
    }

    /// Builds the Python object for a serialised result, raising `RuntimeError` if serialising failed.
    fn load(&self, report: serde_json::Result<String>) -> PyResult<Bound<'py, PyAny>> {
        let text = report.map_err(|error| {
            PyRuntimeError::new_err(format!("cannot serialise the result: {error}"))
        })?;
        self.0.call1((text,))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(verify_batch, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    Ok(())
}

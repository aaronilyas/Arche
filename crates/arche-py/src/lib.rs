//! Thin PyO3 native extension module (`arche._native`) exposing `arche-core` functions to Python.
//! Inputs: `.arc` source `str` or `list[str]`, search paths, run inputs; outputs: `VerificationReport`s and `RunOutcome`s as plain `dict`s.

mod parallel;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyComplex, PyDict};
use std::path::PathBuf;

static FRACTION_TYPE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static ENCODE_FN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static JSON_LOADS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static JSON_DUMPS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static STDLIB_PATH: PyOnceLock<[PathBuf; 1]> = PyOnceLock::new();

fn fraction_type<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
    FRACTION_TYPE.get_or_try_init(py, || Ok(py.import("fractions")?.getattr("Fraction")?.unbind())).map(|o| o.bind(py))
}

fn encode_fn<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
    ENCODE_FN.get_or_try_init(py, || Ok(wrap_pyfunction!(_encode_value, py)?.into_any().unbind())).map(|o| o.bind(py))
}

fn json_loads<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
    JSON_LOADS.get_or_try_init(py, || Ok(py.import("json")?.getattr("loads")?.unbind())).map(|o| o.bind(py))
}

fn json_dumps<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
    JSON_DUMPS.get_or_try_init(py, || Ok(py.import("json")?.getattr("dumps")?.unbind())).map(|o| o.bind(py))
}

/// Return the version of the native kernel.
#[pyfunction]
fn version() -> &'static str {
    arche_core::version()
}

/// Parse and statically check one `.arc` program, given as a `str`.
#[pyfunction]
#[pyo3(signature = (source, search_paths=None))]
fn verify(
    py: Python<'_>,
    source: String,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let report = if let Some(paths) = search_paths {
        let roots = search_roots(py, Some(paths))?;
        py.detach(|| report_json(&source, &roots))
    } else {
        let stdlib = stdlib_slice(py)?;
        py.detach(|| report_json(&source, stdlib))
    };
    JsonLoader::new(py)?.load(report)
}

/// Parse and statically check one `.arc` candidate against an immutable `.arc` spec.
#[pyfunction]
#[pyo3(signature = (spec_src, candidate_src, search_paths=None))]
fn verify_against_spec(
    py: Python<'_>,
    spec_src: String,
    candidate_src: String,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let report = py.detach(|| {
        serde_json::to_string(&arche_core::verify_against_spec(&spec_src, &candidate_src, &roots))
    });
    JsonLoader::new(py)?.load(report)
}

/// Parse and statically check a `list[str]` of candidates against one immutable `.arc` spec in parallel.
#[pyfunction]
#[pyo3(signature = (spec_src, candidates, search_paths=None))]
fn verify_against_spec_batch(
    py: Python<'_>,
    spec_src: String,
    candidates: Vec<String>,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let batch: serde_json::Result<String> = py.detach(|| {
        let reports = parallel::map_ordered(&candidates, |cand| {
            serde_json::to_string(&arche_core::verify_against_spec(&spec_src, cand, &roots))
        });
        join_json_array(reports)
    });
    JsonLoader::new(py)?.load(batch)
}

/// Extract a structural AST `ContractIR` dict from an initial `.arc` source (zero regexes).
#[pyfunction]
#[pyo3(signature = (source, target_system=None))]
fn extract_contract_ir(
    py: Python<'_>,
    source: String,
    target_system: Option<String>,
) -> PyResult<Bound<'_, PyAny>> {
    let json = py.detach(|| {
        serde_json::to_string(&arche_core::extract_contract_ir(&source, target_system.as_deref()))
    });
    JsonLoader::new(py)?.load(json)
}

/// Check a candidate `.arc` source against a `ContractIR` dict, returning `E0017` diagnostics.
#[pyfunction]
#[pyo3(signature = (contract, candidate_src, strict_names=false))]
fn check_contract<'py>(
    py: Python<'py>,
    contract: Bound<'py, PyAny>,
    candidate_src: String,
    strict_names: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let raw: String = json_dumps(py)?.call1((contract,))?.extract()?;
    let ir: arche_core::ContractIR = serde_json::from_str(&raw)
        .map_err(|e| PyValueError::new_err(format!("invalid contract IR: {e}")))?;
    let json = py.detach(|| {
        serde_json::to_string(&arche_core::check_contract(&ir, &candidate_src, strict_names))
    });
    JsonLoader::new(py)?.load(json)
}

/// Parse and statically check a `list[str]` of `.arc` programs in parallel.
#[pyfunction]
#[pyo3(signature = (sources, search_paths=None))]
fn verify_batch(
    py: Python<'_>,
    sources: Vec<String>,
    search_paths: Option<Vec<PathBuf>>,
) -> PyResult<Bound<'_, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let batch: serde_json::Result<String> = py.detach(|| {
        let reports = parallel::map_ordered(&sources, |s| report_json(s, &roots));
        join_json_array(reports)
    });
    JsonLoader::new(py)?.load(batch)
}

fn join_json_array(reports: Vec<serde_json::Result<String>>) -> serde_json::Result<String> {
    let total_len: usize = reports.iter().filter_map(|r| r.as_ref().ok().map(String::len)).sum();
    let mut joined = String::with_capacity(total_len + reports.len() + 2);
    joined.push('[');
    for (index, report) in reports.into_iter().enumerate() {
        if index > 0 {
            joined.push(',');
        }
        joined.push_str(&report?);
    }
    joined.push(']');
    Ok(joined)
}

/// Verify a program and call its function `entry` with `inputs`, a dict by parameter name.
///
/// Supports plain Python numbers/lists/bools/`complex`/`Fraction`, unit-tagged dicts
/// `{"value": ..., "unit": "m/s"}`, and full tagged `RuntimeValue` dicts (`Int`, `Rat`,
/// `Complex`, `Tuple`, `List`, `Struct`, `Enum`). Previous `value` outputs round-trip as inputs.
/// Optional `max_steps` overrides the default execution fuel cap. The GIL is released while running.
#[pyfunction]
#[pyo3(signature = (source, entry, inputs=None, search_paths=None, max_steps=None))]
fn run<'py>(
    py: Python<'py>,
    source: String,
    entry: String,
    inputs: Option<Bound<'py, PyAny>>,
    search_paths: Option<Vec<PathBuf>>,
    max_steps: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let roots = search_roots(py, search_paths)?;
    let serialized = match inputs {
        Some(inputs) => dump_inputs(py, inputs)?,
        None => Ok("{}".to_owned()),
    };
    let outcome = py.detach(|| {
        let outcome = match serialized {
            Ok(inputs) => match arche_core::parse_inputs(&inputs) {
                Ok(inputs) => {
                    arche_core::run_function_with_fuel(&source, &entry, &inputs, &roots, max_steps)
                }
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

/// Converts Python `complex` and `fractions.Fraction` objects into tagged JSON dicts for `json.dumps`.
#[pyfunction]
fn _encode_value<'py>(py: Python<'py>, obj: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(c) = obj.cast::<PyComplex>() {
        let inner = PyDict::new(py);
        inner.set_item("re", c.real())?;
        inner.set_item("im", c.imag())?;
        let out = PyDict::new(py);
        out.set_item("kind", "Complex")?;
        out.set_item("value", inner)?;
        return Ok(out.into_any());
    }
    let frac_ty = fraction_type(py)?;
    if obj.is_instance(frac_ty)? {
        let num = obj.getattr("numerator")?;
        let den = obj.getattr("denominator")?;
        let out = PyDict::new(py);
        out.set_item("kind", "Rat")?;
        if num.extract::<i64>().is_ok() && den.extract::<i64>().is_ok() {
            out.set_item("value", (num, den))?;
        } else {
            out.set_item("value", (num.str()?, den.str()?))?;
        }
        return Ok(out.into_any());
    }
    Err(PyTypeError::new_err(format!(
        "Object of type {} is not JSON serializable",
        obj.get_type().name()?
    )))
}

/// Serialises Python `inputs` with `allow_nan=False`, converting `ValueError`/`TypeError` into a reason string.
fn dump_inputs<'py>(
    py: Python<'py>,
    inputs: Bound<'py, PyAny>,
) -> PyResult<Result<String, String>> {
    let dumps = json_dumps(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("allow_nan", false)?;
    kwargs.set_item("default", encode_fn(py)?)?;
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

fn stdlib_slice(py: Python<'_>) -> PyResult<&'static [PathBuf]> {
    let arr = STDLIB_PATH.get_or_try_init(py, || -> PyResult<[PathBuf; 1]> {
        Ok([py.import("arche.library")?.getattr("STDLIB")?.extract()?])
    })?;
    Ok(arr.as_slice())
}

fn search_roots(py: Python<'_>, paths: Option<Vec<PathBuf>>) -> PyResult<Vec<PathBuf>> {
    let stdlib = stdlib_slice(py)?;
    let mut roots = paths.unwrap_or_default();
    roots.push(stdlib[0].clone());
    Ok(roots)
}

fn report_json(source: &str, search_paths: &[PathBuf]) -> serde_json::Result<String> {
    let report = arche_core::verify_source_with_paths(source, search_paths);
    let mut buf = Vec::with_capacity(2048);
    serde_json::to_writer(&mut buf, &report)?;
    Ok(String::from_utf8(buf).unwrap_or_default())
}

struct JsonLoader<'py>(&'py Bound<'py, PyAny>);

impl<'py> JsonLoader<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        json_loads(py).map(Self)
    }

    fn load(&self, report: serde_json::Result<String>) -> PyResult<Bound<'py, PyAny>> {
        let text = report.map_err(|error| {
            PyRuntimeError::new_err(format!("cannot serialise the result: {error}"))
        })?;
        self.0.call1((text,))
    }
}

#[pymodule(gil_used = false)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(verify_batch, m)?)?;
    m.add_function(wrap_pyfunction!(verify_against_spec, m)?)?;
    m.add_function(wrap_pyfunction!(verify_against_spec_batch, m)?)?;
    m.add_function(wrap_pyfunction!(extract_contract_ir, m)?)?;
    m.add_function(wrap_pyfunction!(check_contract, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    Ok(())
}

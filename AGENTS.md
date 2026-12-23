# Arche — Agent Navigation & Engineering Contract

## Architecture
- `crates/arche-core/`: Pure Rust (`#![forbid(unsafe_code)]`). Owns AST, parser, SI units, traits, validity envelopes, and hypergraph validation. Zero Python dependencies.
- `crates/arche-py/`: Thin PyO3 + Maturin adapter exposing `arche._native`. Zero business logic—only type conversion, GIL release, and error mapping.
- `python/arche/`: Public Python API, scientific oracles (SymPy/conservation/SciPy), differentiable simulator, RL environments & multi-domain benchmarks, error-gated trainer, verification scoring, and CLI.
- `stdlib/`: Domain modules in `.arc` syntax.

## Agent-Navigable Code Rules
- **File size cap:** <= 300 lines per file. Split by responsibility, never by arbitrary layers.
- **Explicit exports:** Every module starts with a 2-line doc comment stating its exact input/output types.
- **No magic:** Use `thiserror` for all `arche-core` errors (`ArcheError` enum); never `unwrap()` in library code.
- **Flat traits over OOP:** All physical/scientific behaviors are composable traits, never deep inheritance.

## Test Budget (Anti-Bloat)
- **Max 3–5 high-signal tests per module:** Test invariants, boundary failures (unit mismatch, regime violation), and 1 happy-path integration test.
- **No redundant unit tests** for trivial getters, derives, or formatting.

## Git Branch Discipline
- **Max 1 active feature branch at a time** (e.g., `feat/p1-scaffold`).
- Never branch off a feature branch. When acceptance criteria pass (`cargo test` + `pytest`), squash-merge to `main` and immediately delete the branch.

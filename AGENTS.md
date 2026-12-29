# Arche — Agent Navigation & Engineering Contract

## Architecture
- `crates/arche-core/`: Pure Rust (`#![forbid(unsafe_code)]`). Owns AST, parser, rational SI units, STEM types/closures, traits, validity envelopes, diagram hypergraphs, chemistry stoichiometry/valence, locked `spec` contracts, `derive` Tier-1 prover/property fuzzer, and fuel-capped runtime/solvers. Zero Python dependencies.
- `crates/arche-py/`: Thin PyO3 + Maturin adapter exposing `arche._native` (`verify*`, `verify_against_spec*`, `extract_contract_ir`, `check_contract`, `run`). Zero business logic—only type conversion, GIL release, and error mapping.
- `python/arche/`: Public Python API, Tier-2 scientific oracles (SymPy, optional Z3 SMT, conservation, SciPy), interactive goal extraction & Unix-socket JSON-RPC Goal Server, differentiable simulator, RL environments (`CodeRepairEnv`, `NextStateEnv`, 224-family `MultiDomainCurriculum` & validators), error-gated trainer, tiered verification scoring, and CLI.
- `stdlib/`: Multi-domain `.arc` modules (`core`, `physics`, `chemistry`, `biology`, `math`, `engineering`, `cs`).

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

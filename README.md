# Arche

Arche is a hybrid Rust/Python scientific modeling language, dimensional verifier, multi-oracle certifier, differentiable physics simulator, and error-gated RL environment. It checks SI units, validity regimes, idealization assumptions, and hypergraph conservation laws in a zero-`unsafe` Rust kernel, discharges symbolic/numerical proof obligations in parallel Python workers, and turns physical breakdowns into quantitative signals and gradients for ML training.

## Architecture

| Path | Role |
| :--- | :--- |
| `crates/arche-core/` | Pure Rust (`#![forbid(unsafe_code)]`): lexer, parser, module resolver, SI dimensional algebra, validity envelopes, diagram/conservation validator, and typed `.arc` function interpreter. Zero Python dependencies. |
| `crates/arche-py/` | Thin PyO3 + Maturin extension (`arche._native`) exposing GIL-released `verify`, `verify_batch`, and `run`. |
| `python/arche/` | Public Python API: parallel SymPy/SciPy/conservation oracles, deterministic error scoring (`score_verification`), NumPy/SciPy & PyTorch simulators (`SystemSimulator`, `DifferentiableSystem`), RL environments (`CodeRepairEnv`, `NextStateEnv`), error-gated trainer (`ErrorGatedTrainer`), benchmarks, and CLI. |
| `stdlib/` | Bundled multi-domain `.arc` standard library (`core/traits.arc`, `physics/diffusion.arc`, `physics/mechanics.arc`, `physics/thermodynamics.arc`, `physics/fluids.arc`, `engineering/circuits.arc`). |

## Quickstart

Requires Rust (stable) and Python `>= 3.10`.

```bash
# Build and install the native extension + `arche` CLI in editable mode
python -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"
.venv/bin/maturin develop

# Verify the Rust kernel and Python test suite
cargo test
.venv/bin/pytest
```

Install without `[ml]` if you only need static verification, `arche.run`, and SymPy certification (PyTorch is imported lazily only when using `DifferentiableSystem` or `ErrorGatedTrainer`).

## The `.arc` Language

An `.arc` file combines modular imports, flat composable traits, fields with validity envelopes, concrete physical systems, typed hypergraph diagrams, and executable dimension-checked functions:

```arc
import core::traits;

trait HasOscillator {
    x: m; v: m/s; k_spring: N/m; c_damp: N*s/m;
}

field DampedMechanics : HasMass + HasOscillator {
    speed: m/s; c_light: m/s;
    regime: m > 0;                      // hard physical validity constraint
    regime: k_spring > 0;
    regime: c_damp >= 0;
    assume: speed < 0.01 * c_light;     // soft idealization guard
}

system DampedOscillator : DampedMechanics {
    params:
        m = 2 kg, k_spring = 18 N/m, c_damp = 0.4 N*s/m,
        c_light = 299792458 m/s, x = 0.2 m, v = 0 m/s, speed = abs(v);
    eq: ddt(x) = v;
    eq: ddt(v) = -(k_spring * x + c_damp * v) / m;
}

diagram RCBranch {
    node supply (out i: Current, out v: Voltage);
    node junction : Conserves (in i: Current, in v: Voltage, out a: Current, out b: Current);
    node r_load (in i: Current);
    node c_load (in i: Current);
    wire supply.i -> junction.i;
    wire supply.v -> junction.v;
    wire junction.a -> r_load.i;
    wire junction.b -> c_load.i;
}

fn kinetic_energy(m: kg, v: vec3<m/s>) -> J {
    let speed = norm(v);
    0.5 * m * speed^2
}

fn decay(x0: mol/m^3, k: 1/s, dt: s, steps: 1) -> mol/m^3 {
    let mut x = x0;
    for i in 0..steps {
        if x > 0 mol/m^3 { x = x - k * x * dt; } else { x = 0 mol/m^3; }
    }
    x
}
```

Supported constructs include SI units and prefixes (`nm`, `µm`, `kOhm`, `uF`, `Pa*s`, `J/(mol*K)`), `vec2`/`vec3`/`mat2`/`mat3` with SI unit tags, `bool`, `let`/`let mut`, `if`/`else`, `for i in a..b`, differential operators (`ddt`, `grad`, `div`, `curl`, `laplacian`), and vector builtins (`dot`, `cross`, `norm`).

## Verification, Oracles, and Pure-Rust Execution

```python
import arche

source = (arche.library.STDLIB / "physics/diffusion.arc").read_text()

# Fast GIL-released static verification (single or parallel batch)
report = arche.verify(source)
reports = arche.verify_batch([source, "fn ok() -> 1 { 1 }"])
signal = arche.score_verification(report)  # quantitative error, tiered reward, span penalties

# End-to-end certification: Rust static check + SymPy regimes + conservation + SciPy consistency
cert = arche.certify(source, timeout=5.0)
certs = arche.certify_batch([source], timeout=5.0)
assert cert.passed

# Execute typed `.arc` functions directly in the Rust runtime
mech = (arche.library.STDLIB / "physics/mechanics.arc").read_text()
out = arche.run(mech, "kinetic_energy", {"m": {"value": 2, "unit": "kg"}, "v": {"value": [3, 4, 0], "unit": "m/s"}})
assert out["value"]["value"] == 25.0  # Joules in SI base units
```

## Simulation and Error-Gated RL Training

`SystemSimulator` (NumPy/SciPy RK4 & LSODA) and `DifferentiableSystem` (PyTorch autograd) compile verified systems into executable time-steppers that track constraint margins (`regime:` and `assume:`), equation residuals, and conservation balances at every step:

```python
import torch
from arche import (
    CodeRepairEnv,
    DifferentiableSystem,
    ErrorGatedTrainer,
    NextStateEnv,
    SystemSimulator,
)
from arche.library import STDLIB

src = (STDLIB / "physics/thermodynamics.arc").read_text()

# Reference simulation & consequence detection
sim = SystemSimulator.from_source(src, "NewtonCooling")
step = sim.step({"T": 360.0}, dt=1.0)  # step.next_state, step.valid, step.regime_margins

# Differentiable physics loss for gradient-based learning
diff = DifferentiableSystem.from_source(src, "NewtonCooling")
t_pred = torch.tensor(355.0, dtype=torch.float64, requires_grad=True)
loss = diff.physics_loss({"T": 360.0}, {"T": t_pred}, dt=1.0)
loss.backward()

# Stateful RL environments & instant error-gated gradient updates
code_env = CodeRepairEnv(max_steps=4)
state_env = NextStateEnv.from_source(src, "NewtonCooling", default_dt=1.0)
# ErrorGatedTrainer triggers scaled, clipped GD immediately when error >= threshold
```

## CLI Usage

```bash
# Static verification + error scoring (exit 0 if Verified/Conditional without diagnostics)
arche check stdlib/physics/diffusion.arc [--json] [-I path]

# Full static + SymPy + conservation + SciPy certification (exit 0 iff certified)
arche certify stdlib/engineering/circuits.arc [--timeout 5.0] [--json] [-I path]

# Execute a typed `.arc` function with SI-unit or JSON inputs
arche run stdlib/physics/mechanics.arc kinetic_energy \
    --input "m=2 kg" --input "v=[3,4,0] m/s" [--json] [-I path]

# Run the multi-domain next-state error-gated training benchmark (diffusion, thermodynamics, circuits)
arche bench --steps 40 --seed 0 [--json]
```

## Standard Library

- `stdlib/core/traits.arc` — Shared capabilities (`Conserves`, `HasDiffusion`, `HasFreeEnergy`, `HasTemperature`, `HasMass`, `HasContinuum`).
- `stdlib/physics/diffusion.arc` — Fickian diffusion (`GlucoseInWater`) with continuum, stability, and second-law obligations.
- `stdlib/physics/mechanics.arc` — Damped harmonic oscillator (`DampedOscillator`), non-relativistic idealization guard, and `vec3` helpers (`kinetic_energy`, `momentum`, `step_oscillator`).
- `stdlib/physics/thermodynamics.arc` — Ideal gas & Newtonian thermal relaxation (`NewtonCooling`) with entropy production and low-pressure idealization.
- `stdlib/physics/fluids.arc` — Hagen-Poiseuille viscous pipe flow (`LaminarPipeFlow`) with laminar (`Re < 2300`) and incompressible (`Ma < 0.3`) guards.
- `stdlib/engineering/circuits.arc` — Linear RC discharge (`RCDischarge`), Kirchhoff current-conserving diagram (`RCBranch`), and `rc_step`.

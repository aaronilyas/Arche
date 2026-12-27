# Arche

**Arche** is a typed scientific programming language, sub-millisecond Rust dimensional/regime verifier, multi-oracle certifier, differentiable physics simulator, and error-gated RL environment.

It is built for two tightly coupled workflows:
1. **Verifiable scientific modeling & execution** — write modular `.arc` code with SI units, vectors/matrices, validity regimes (`regime:`), idealization guards (`assume:`), conserving hypergraph diagrams (`diagram`), molecular covalent graphs (`molecule`), reaction networks (`network`), and pure functions (`fn`), checked and executed in pure Rust (`#![forbid(unsafe_code)]`).
2. **Training local neural networks & LLMs via physical consequences** — convert every unit mismatch, regime violation, broken idealization, or unstable rollout into a quantitative error magnitude, tiered RL reward, byte-exact token credit assignment mask, or differentiable PyTorch physics loss.

---

## System Pipeline

```text
.arc source / state prediction
  │
  ├─► arche-core (Rust, GIL-released, sub-ms)
  │     ├─ Lexer, parser, module resolver (`import`), tensor + SI typechecker
  │     ├─ Static validity-envelope (`regime:` / `assume:`) & diagram hypergraph checker
  │     ├─ Exact rational (`i128`) stoichiometry, Lewis graph valence & Wegscheider cycle checker
  │     └─ Pure-Rust typed evaluator (`arche.run`)
  │
  ├─► Parallel Oracles (Python worker pool)
  │     ├─ SymPy symbolic prover (undecided regimes & zero-tolerance symbolic detailed balance)
  │     ├─ Conservation oracle (`Conserves` node inflow/outflow balances)
  │     └─ SciPy numerical consistency oracle (algebraic / static-regime contradictions)
  │
  └─► Training & RL Signal Layer
        ├─ `score_verification()`  → tiered reward [-1, 1], total_error, byte-span weights
        ├─ `SystemSimulator`       → NumPy/SciPy RK4 & LSODA reference rollouts + margins
        ├─ `DifferentiableSystem`  → PyTorch autograd next-state + smooth barrier losses
        └─ `ErrorGatedTrainer`     → instant clipped GD fired only when `error >= threshold`
```

---

## Installation & Quick Check

Requires **Rust (stable)** and **Python `>= 3.10`**.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"   # numpy/scipy are core deps (verify/certify/sim); `ml` adds torch for DifferentiableSystem, ErrorGatedTrainer & `arche bench`
.venv/bin/maturin develop              # compiles arche._native and installs the `arche` CLI

cargo test && .venv/bin/pytest         # verify Rust kernel (45 tests) + Python suite (130 tests; 83 active / 12 frontier scientific cases)
.venv/bin/pytest tests/scientific/ --tier tier0_instant  # fast <1s static/runtime scientific gate
.venv/bin/arche bench --steps 56       # run 4-domain next-state benchmark (diffusion, thermodynamics, circuits, mechanics)
```

`torch` is imported lazily — `import arche` stays fast and works in lightweight verifier workers without loading PyTorch.

---

## Practical Recipes for RL on Local Models

### 1. Drop-In GRPO / RLVR Reward Function (TRL, Unsloth, vLLM, or Custom Loop)

Use `verify_batch` for high-throughput static rollouts (multi-core Rust, GIL-released) or `certify_batch` when you also want SymPy regime proofs, conservation checks, and SciPy consistency:

```python
import arche
from arche import score_verification

def arche_reward_fn(
    completions: list[str],
    *,
    certify: bool = False,
    timeout: float = 2.0,
) -> list[float]:
    """Tiered RLVR reward in [-1.0, 1.0] for local LLM code completions."""
    if certify:
        certs = arche.certify_batch(completions, timeout=timeout)
        return [
            score_verification(
                c.report,
                c.certificates,
                conservation_certificates=c.conservation_certificates,
                consistency_certificates=c.consistency_certificates,
            ).reward
            for c in certs
        ]
    reports = arche.verify_batch(completions)
    return [score_verification(r).reward for r in reports]
```

**Reward hierarchy (`score_verification`):**

| Failure Tier | Reward Range | Error Metric Driving Magnitude |
| :--- | :--- | :--- |
| Syntax (`E0001`) | `[-1.00, -0.60)` | Parse error count & severity |
| Units / Names / Diagram (`E0002`, `E0005`, `E0007`…) | `[-0.60, -0.20)` | SI dimensional L1 distance `sum(\|e_exp - e_found\|)` |
| Hard Regime / Detailed Balance / Idealization (`E0004`, `E0011`, `E0016`) | `[-0.20, +0.25)` | Normalized SI margin or cycle log-ratio `\|ln(LHS/RHS)\|` |
| Symbolic / Consistency Oracle (`E0006`) | `[+0.25, +0.65)` | Proof refutation / numerical residual |
| Conservation / Stoichiometry (`E0015`) | `[+0.65, +0.90)` | Net inflow/outflow, element/charge, or valence imbalance |
| Fully Verified & Certified | `+1.00` | `total_error == 0.0` |

Invalid programs are rejected in Rust before reaching any Python oracle worker.

---

### 2. Token-Level Credit Assignment & Error-Gated RL on a Local HF Model

Every Rust diagnostic carries exact byte spans, so Arche projects physical errors directly onto the offending tokens (e.g. `m/s` instead of `m^2/s`) via `project_spans_to_tokens`. You can plug those weights straight into a token-level policy-gradient (GRPO/REINFORCE) step that fires **only** when `signal.should_update` (`total_error >= threshold`):

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import arche
from arche import ErrorGatedTrainer, project_spans_to_tokens, score_verification

model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # any local HF causal LM
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

# Suppose `candidate_src` was sampled from the local model (and `baseline_reward` is the group mean reward):
report = arche.verify(candidate_src)
signal = score_verification(report, threshold=0.10)  # parses errors -> reward, spans, gate

if signal.should_update:
    enc = tokenizer(candidate_src, return_offsets_mapping=True, return_tensors="pt")
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()][1:]
    input_ids = enc["input_ids"].cuda()

    logits = model(input_ids=input_ids).logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)

    # Pass `source=candidate_src` so UTF-8 byte spans (`µm`, `°C`) align cleanly with HF character offsets.
    span_w = torch.tensor(
        project_spans_to_tokens(signal.span_penalties, offsets, source=candidate_src),
        device=logits.device,
    )
    token_w = 0.1 + 0.9 * (span_w / span_w.sum().clamp_min(1e-8)) * len(offsets)
    # Never use raw `signal.reward` as a policy-gradient advantage: mild regime/idealization errors
    # still have positive rewards up to +0.25 and oracle/conservation errors sit in [+0.25, +0.90).
    # Center against a group baseline (`reward - baseline_reward`) or pass `baseline=None` for `-signal.total_error`.
    advantage = ErrorGatedTrainer.compute_rl_advantage(signal, baseline=baseline_reward)
    loss = -(advantage * token_w * log_probs.squeeze(0)).mean() * signal.update_scale

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

When you have a repaired target sequence (online SFT / distillation), use `ErrorGatedTrainer.step_code_tokens(logits, target_ids, candidate_src, offsets)` directly — it applies span-weighted token-level cross-entropy over aligned `(logits, target_ids, token_offsets)` of equal sequence length, wrapping threshold gating, UTF-8 span projection, gradient clipping, and optimizer stepping in one call.

---

### 3. Multi-Turn Self-Repair Rollout Loop (`CodeRepairEnv` + `CurriculumGenerator`)

`CurriculumGenerator` produces deterministic, disjoint `train` and `eval` parameter splits across valid systems, unit mismatches, regime violations, and overly idealized assumptions (`assume:`):

```python
from arche import CodeRepairEnv, CurriculumGenerator

curriculum = CurriculumGenerator(seed=42)
train_tasks = curriculum.sample_train(16)
eval_tasks = curriculum.sample_eval(16)  # disjoint physical scales (D, L, c, T, k, dt)

env = CodeRepairEnv(max_steps=4, threshold=0.05)

for task in train_tasks:
    obs = env.reset(task)
    while True:
        # Feed `obs.source` + `obs.diagnostics` to your local model to propose a fix:
        candidate_edit = obs.source  # replace with local LLM generation
        step = env.step(candidate_edit, certify_oracles=False)
        if step.done:
            print(task.name, f"reward={step.reward:.2f}", step.info["breakdown"])
            break
```

Use `env.step_batch(candidates, certify_oracles=True)` to score `K` parallel completions per prompt without advancing the episode cursor.

---

### 4. Continuous Next-State Physics World Model (`NextStateEnv` + `DifferentiableSystem`)

Train a local neural network to predict physical next states while backpropagating directly through compiled `.arc` ODE/algebraic dynamics and smooth regime/assumption barriers:

```python
import math, torch
from torch import nn
from arche import CurriculumGenerator, ErrorGatedTrainer, NextStateEnv, ReplayBuffer

gen = CurriculumGenerator(seed=0)
train_sc = gen.sample_train(16, valid_only=True)
eval_sc = gen.sample_eval(12, valid_only=True)
env = NextStateEnv.from_scenario(train_sc[0])

class NextStateNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, state: dict[str, float], controls: dict[str, float], dt: float):
        x = torch.tensor(
            [(math.log(controls["D"]) + 21.0) / 3.0, (math.log(controls["k"]) - 9.0) / 2.0, math.log(dt)],
            dtype=torch.float32,
        )
        c0 = torch.tensor(state["c"], dtype=torch.float64)
        return {"c": c0 * (1.0 + self.net(x).squeeze().to(torch.float64))}

model = NextStateNet()
trainer = ErrorGatedTrainer(
    model,
    torch.optim.Adam(model.parameters(), lr=3e-2),
    threshold=0.015,                      # instant GD fires only on large enough error
    replay_ratio=0.25,                    # mixes replay samples to prevent forgetting
    replay_buffer=ReplayBuffer(capacity=256, seed=0),
)

for epoch in range(10):
    for sc in train_sc:
        rec = trainer.step_next_state(env, sc.initial_state, controls=sc.controls, dt=sc.dt)
```

---

## `.arc` Language & Pure-Rust Runtime

An `.arc` file supports module `import`s, composable `trait`s, `field` validity envelopes (`regime:` hard laws vs. `assume:` soft idealizations), `system` equations, conserving `diagram` hypergraphs, covalent `molecule` graphs (IUPAC `Z=1..118` main-group Lewis/octet validation with conservative `UNKNOWN` for `d`/`f`-block atoms), chemical `network`s (exact rational elemental/charge balance, `ReactionNetworkIR` stoichiometry matrix $S$ & cycle basis $\ker(S_{\text{int}})$, and Wegscheider detailed balance), typed vectors/matrices (`vec2`/`vec3`/`mat2`/`mat3`), and pure executable functions (`fn`, `let`/`let mut`, `if`/`else`, `for i in a..b`):

```arc
import core::traits;
import chemistry::stoichiometry;

field DampedMechanics : HasMass {
    x: m; v: m/s; k_spring: N/m; c_damp: N*s/m; speed: m/s; c_light: m/s;
    regime: m > 0;                      // hard physical law
    regime: k_spring > 0 && c_damp >= 0;
    assume: speed < 0.01 * c_light;     // soft non-relativistic idealization
}

network MethaneCombustion {
    species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;
    rxn burn: CH4 + 2 O2 -> CO2 + 2 H2O;
    require: element_balance, charge_balance;
}

fn kinetic_energy(m: kg, v: vec3<m/s>) -> J {
    let speed = norm(v);
    0.5 * m * speed^2
}
```

Execute verified `.arc` functions directly in Rust from Python with automatic SI conversion:

```python
import arche
from arche.library import STDLIB

mech = (STDLIB / "physics/mechanics.arc").read_text()
out = arche.run(mech, "kinetic_energy", {"m": {"value": 2, "unit": "kg"}, "v": {"value": [3, 4, 0], "unit": "m/s"}})
assert out["value"]["value"] == 25.0  # Joules [L^2 M T^-2]
```

---

## CLI & Standard Library

```bash
arche check stdlib/physics/diffusion.arc [--json] [-I dir]    # static check + error score
arche certify stdlib/engineering/circuits.arc [--timeout 5.0] # static + SymPy + conservation + SciPy
arche run stdlib/physics/mechanics.arc kinetic_energy --input "m=2 kg" --input "v=[3,4,0] m/s"
arche bench --steps 56 --seed 0 [--domains ...] [--json]      # 4-domain next-state benchmark (diffusion, thermodynamics, circuits, mechanics)
```

| Module | Contents |
| :--- | :--- |
| [stdlib/core/traits.arc](stdlib/core/traits.arc) | `Conserves`, `HasDiffusion`, `HasFreeEnergy`, `HasTemperature`, `HasMass`, `HasContinuum` |
| [stdlib/physics/diffusion.arc](stdlib/physics/diffusion.arc) | `FickianDiffusion`, `GlucoseInWater` (continuum, stability, 2nd-law obligations) |
| [stdlib/physics/mechanics.arc](stdlib/physics/mechanics.arc) | `DampedOscillator`, non-relativistic guard, `vec3` `kinetic_energy` / `step_oscillator` |
| [stdlib/physics/thermodynamics.arc](stdlib/physics/thermodynamics.arc) | `NewtonCooling`, ideal-gas low-pressure guard, entropy production |
| [stdlib/physics/fluids.arc](stdlib/physics/fluids.arc) | `LaminarPipeFlow`, `Re < 2300` & `Ma < 0.3` guards, `reynolds_number` |
| [stdlib/engineering/circuits.arc](stdlib/engineering/circuits.arc) | `RCDischarge`, Kirchhoff conserving `RCBranch` diagram, `rc_step` |
| [stdlib/chemistry/stoichiometry.arc](stdlib/chemistry/stoichiometry.arc) | `HasConcentration`, `HasRateConstants`, `HasMolarMass`, and validated covalent molecules (`Water`, `CarbonDioxide`, `Dioxygen`, `Dihydrogen`, `Methane`, `Proton`, `Hydroxide`, `Ammonia`) |

## Repository Layout

- `crates/arche-core/` — Pure Rust (`#![forbid(unsafe_code)]`, `thiserror`, zero Python deps): parser, resolver, SI/tensor typechecker, regime/diagram checker, exact rational stoichiometry/valence/Wegscheider checker, runtime.
- `crates/arche-py/` — Thin PyO3 + Maturin bridge (`arche._native`: `verify`, `verify_batch`, `run`).
- `python/arche/` — `scoring.py`, `certification.py`, `oracles/`, `sim/`, `env/`, `trainer/`, `cli.py`.
- `tests/scientific/` — 19-subdomain scientific verification suite (95 cases: 83 `active`, 12 `frontier`) across `tier0_instant`, `tier1_core`, and `tier2_deep`.

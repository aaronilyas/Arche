# Arche

**Arche** is a typed scientific programming language, 3-tier hybrid verifier (sub-millisecond Rust kernel + algebraic/property prover + SymPy/Z3/SciPy oracles), interactive goal server, differentiable physics simulator, and multi-domain RLVR environment.

It is built for two tightly coupled workflows:
1. **Verifiable scientific modeling, proofs & execution** — write modular `.arc` code with rational SI dimensions (`m^(3/2)`), STEM types (`int`, `rat`, `complex<U>`, tuples, `struct`, `enum`, `List<T>`), closures & numerical solvers (`integrate`, `solve_root`, `linear_solve`, `ode_step`), `field` regimes (`regime:` / `assume:`), `system` ODEs, `diagram` hypergraphs, covalent `molecule`s, chemical `network`s, locked `spec` contracts, and step-by-step `derive` proofs, verified and executed in pure Rust (`#![forbid(unsafe_code)]`).
2. **Training local neural networks & LLMs via physical consequences** — convert every spec breach, unit mismatch, failed derivation step, regime violation, or unstable rollout into a quantitative error magnitude, tiered RLVR reward, byte-exact token credit mask, Lean-style goal feedback, or differentiable PyTorch physics loss.

---

## 3-Tier Verification & RL Pipeline

```text
.arc source (+ optional locked `spec`) / state prediction
  │
  ├─► Tier 0 — arche-core Static Checker (Rust, GIL-released, sub-ms)
  │     ├─ Lexer, parser, `import` resolver, rational SI + STEM/closure typechecker
  │     ├─ Locked `spec` / `implements` AST contract checker (`E0017`) & `fn` contracts
  │     ├─ Static `regime:` / `assume:` envelopes & conserving `diagram` hypergraphs
  │     └─ Exact `i128` stoichiometry, Lewis octet/valence & Wegscheider cycle checker
  │
  ├─► Tier 1 — arche-core Prover & Runtime (Rust, ms)
  │     ├─ Fast algebraic equivalence for `derive` steps (`E0018`) & `ensures:` clauses
  │     ├─ Property-based falsification with shrunk `Counterexample`s
  │     └─ Fuel-capped runtime (`arche.run`): `fn`/`derive`, `system` ODEs, `network` queries, solvers
  │
  ├─► Tier 2 — Parallel Oracles (Python worker pool)
  │     ├─ SymPy symbolic prover + optional `z3-solver` real-arithmetic SMT prover
  │     ├─ Conservation oracle (`Conserves` node inflow/outflow balances)
  │     └─ SciPy numerical consistency oracle (algebraic / static-regime contradictions)
  │
  └─► Interactive Goals, RLVR & Differentiable Sim Layer
        ├─ `arche goals` / `arche serve` → Lean-style remaining goals & JSON-RPC 2.0 Goal Server
        ├─ `score_verification()`        → tiered reward [-1, 1], total_error, byte-span weights
        ├─ `MultiDomainCurriculum`       → 224 locked-spec STEM task families + soundness/leakage gates
        ├─ `SystemSimulator` / `DifferentiableSystem` → NumPy/SciPy & PyTorch autograd rollouts
        └─ `ErrorGatedTrainer`           → instant clipped GD fired only when `error >= threshold`
```

---

## Installation & Quick Check

Requires **Rust (stable)** and **Python `>= 3.10`**.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"   # numpy/scipy are core deps; `ml` adds torch (`z3-solver` is optional for SMT)
.venv/bin/maturin develop              # compiles arche._native and installs the `arche` CLI

cargo test && .venv/bin/pytest         # verify Rust kernel (83 tests) + Python suite (195 tests)
.venv/bin/pytest tests/scientific/ --tier tier0_instant  # fast <1s static/runtime scientific gate
.venv/bin/arche bench --steps 56       # run 4-domain next-state benchmark (diffusion, thermodynamics, circuits, mechanics)
```

`torch` (and optional `z3-solver`) are imported lazily — `import arche` stays fast in lightweight verifier workers.

---

## Practical Recipes for RL on Local Models

### 1. Drop-In GRPO / RLVR Reward Function (Standalone or Locked-Spec)

Use `verify_batch` / `verify_against_spec_batch` for high-throughput multi-core Rust rollouts, or `certify_batch` / `certify_against_spec_batch` when discharging Tier-2 SymPy/Z3/conservation/SciPy obligations:

```python
import arche
from arche import score_verification

def arche_reward_fn(
    completions: list[str], *, spec_src: str | None = None, certify: bool = False, timeout: float = 2.0
) -> list[float]:
    """Tiered RLVR reward in [-1.0, 1.0] for local LLM completions."""
    if certify:
        certs = (
            arche.certify_against_spec_batch(spec_src, completions, timeout=timeout)
            if spec_src else arche.certify_batch(completions, timeout=timeout)
        )
        return [
            score_verification(
                c.report, c.certificates,
                conservation_certificates=c.conservation_certificates,
                consistency_certificates=c.consistency_certificates,
            ).reward
            for c in certs
        ]
    reports = arche.verify_against_spec_batch(spec_src, completions) if spec_src else arche.verify_batch(completions)
    return [score_verification(r).reward for r in reports]
```

**Reward hierarchy (`score_verification`, `E0001`–`E0018`):**

| Failure Tier | Reward Range | Error Metric Driving Magnitude |
| :--- | :--- | :--- |
| Spec Contract (`E0017`) | `[-1.00, -0.80)` | Signature tampering, missing `implements`, or broken `ensures:` |
| Syntax (`E0001`) | `[-1.00, -0.60)` | Parse error count & severity |
| Units / Types / Names / Diagram (`E0002`, `E0003`, `E0005`, `E0007`–`E0010`, `E0012`–`E0014`) | `[-0.60, -0.20)` | SI dimensional L1 distance `sum(\|e_exp - e_found\|)` |
| Derive Step (`E0018`) | `[-0.55, -0.10)` | Refuted or pending derivation steps (`by: definition / algebra / ...`) |
| Hard Regime / Detailed Balance / Idealization (`E0004`, `E0011`, `E0016`) | `[-0.20, +0.25)` | Normalized SI margin or cycle log-ratio `\|ln(LHS/RHS)\|` |
| Symbolic / Consistency Oracle (`E0006`) | `[+0.25, +0.65)` | Proof refutation / numerical residual |
| Conservation / Stoichiometry (`E0015`) | `[+0.65, +0.90)` | Net inflow/outflow, element/charge, or valence imbalance |
| Fully Verified & Certified | `+1.00` | `total_error == 0.0` |

Invalid programs and Tier-1 counterexamples are rejected in Rust before reaching any Python oracle worker.

---

### 2. Token-Level Credit Assignment & Error-Gated RL on a Local HF Model

Every diagnostic and derivation failure carries exact byte spans, so `project_spans_to_tokens` maps physical errors directly onto offending tokens (handling UTF-8 offsets such as `µm`, `°C`). Gate updates with `signal.should_update` (`total_error >= threshold`):

```python
import torch, torch.nn.functional as F
import arche
from arche import ErrorGatedTrainer, project_spans_to_tokens, score_verification

report = arche.verify(candidate_src)  # or arche.verify_against_spec(spec_src, candidate_src)
signal = score_verification(report, threshold=0.10)

if signal.should_update:
    enc = tokenizer(candidate_src, return_offsets_mapping=True, return_tensors="pt")
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()][1:]
    input_ids = enc["input_ids"].cuda()
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)

    span_w = torch.tensor(
        project_spans_to_tokens(signal.span_penalties, offsets, source=candidate_src), device=logits.device
    )
    token_w = 0.1 + 0.9 * (span_w / span_w.sum().clamp_min(1e-8)) * len(offsets)
    # Center against a group baseline (or `baseline=None` for `-signal.total_error`); never use raw `signal.reward`.
    advantage = ErrorGatedTrainer.compute_rl_advantage(signal, baseline=baseline_reward)
    loss = -(advantage * token_w * log_probs.squeeze(0)).mean() * signal.update_scale
    optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
```

For online SFT / distillation with a repaired target sequence, call `ErrorGatedTrainer.step_code_tokens(logits, target_ids, candidate_src, offsets)` directly.

---

### 3. Multi-Domain STEM Curriculum, Goal-Guided Repair & World Models

`MultiDomainCurriculum` procedurally generates **224 locked-spec task families** (170 train-eligible, 54 held-out eval-only) across **9 STEM domains** (`mathematics`, `physics`, `chemistry`, `biology`, `computer_science`, `engineering`, `electromagnetism`, `statistics`, `thermodynamics`) and **4 archetypes** (`fn_synthesis`, `derive_proof`, `bug_repair`, `physical_model`), backed by anti-dummy validation (`validate_curriculum`), `check_split_leakage`, and `check_benchmark_contamination`:

```python
from arche import CodeRepairEnv, MultiDomainCurriculum, format_goals_text, validate_curriculum

curriculum = MultiDomainCurriculum(seed=42)
train_tasks = curriculum.sample_train(16)
eval_tasks = curriculum.sample_eval(16, eval_mode="all")  # held-out families + OOD parameter regimes

# Multi-turn repair with locked specs, structured diagnostics, counterexamples, and Lean-style goals:
env = CodeRepairEnv(max_steps=4, threshold=0.05)
obs = env.reset(source=starter_src, spec_source=train_tasks[0].spec_source)
print(format_goals_text(obs.goals))
step = env.step(candidate_edit, certify_oracles=True)  # or env.step_batch(candidates)
```

For continuous next-state world models, pair `CurriculumGenerator` (valid scenarios) with `NextStateEnv` + `DifferentiableSystem` + `ErrorGatedTrainer.step_next_state(...)` and `ReplayBuffer` to backpropagate directly through compiled `.arc` ODE/algebraic dynamics and smooth regime barriers.

---

## `.arc` Language, Specs, Proofs & Pure-Rust Runtime

An `.arc` module supports:
- **Types & SI units**: rational dimension exponents (`m^(3/2)`, `sqrt` of odd powers), `int` (checked `i64`), exact `rat` (`i128`), `complex<U>`, tuples `(T1, T2)`, `struct`, `enum`, dynamic `List<T>`, `vec2`/`vec3`/`mat2`/`mat3`, built-in SI constants (`pi`, `e`, `c`, `G`, `h`, `hbar`, `k_B`, `N_A`, `R`, `g_0`, `eps_0`, `mu_0`), STEM built-ins (`atan2`, `asin`/`acos`/`atan`, `sinh`/`cosh`, `log10`/`log2`, `pow`, `min`/`max`, `floor`/`ceil`/`round`, `sum`/`prod`, `re`/`im`/`conj`), and units (`deg`, affine `degC`/`degF`, `atm`, `mmHg`, `cal`, `M`, `day`, `yr`, `rpm`, `bit`, `byte`).
- **Control flow, closures & solvers**: `let`/`let mut`, `if`/`else`, `while` (fuel-capped), `for` ranges/iterables, `match`, compound assignments (`+=`, `-=`, `*=`, `/=`, `%=`), `%`, typed closures (`|x: m| -> m^2 { ... }`), and dimension-checked numerical solvers (`integrate`, `solve_root`, `linear_solve`, `ode_step`).
- **Unified models, contracts & proofs**: `trait`, `field` (`regime:` / `assume:`), `system` instantiation & `simulate(sys, dt, steps)`, `diagram` hypergraphs, covalent `molecule`s & `network` stoichiometry queries (`Net.stoichiometry`, `Net.conservation_laws`, Wegscheider detailed balance), `fn` contracts (`in Field`, `requires:`, `ensures:`), immutable `spec` / `implements` blocks with `property: forall`, and step-verified `derive` proofs:

```arc
spec PendulumSpec {
    derive period(l: m, g: m/s^2) -> s
        requires: l > 0 m, g > 0 m/s^2
        ensures: result == 2 * pi * sqrt(l / g);
    property: forall l in 0.1 m .. 10 m => period(l, 9.81 m/s^2) > 0 s;
}

implements PendulumSpec;
derive period(l: m, g: m/s^2) -> s
    requires: l > 0 m, g > 0 m/s^2
    ensures: result == 2 * pi * sqrt(l / g)
{
    step omega = sqrt(g / l)          by: definition;
    step T     = 2 * pi / omega       by: algebra;
    step       = 2 * pi * sqrt(l / g) by: algebra;
    conclude T
}
```

Execute verified `fn` or `derive` entrypoints directly in Rust from Python (with native `complex`, `Fraction`, tagged dicts, SI conversion, and optional `max_steps` fuel cap):

```python
import arche
out = arche.run(src, "period", {"l": {"value": 1.0, "unit": "m"}, "g": {"value": 9.81, "unit": "m/s^2"}})
assert out["diagnostics"] == []  # ~2.006 s [T]
```

---

## CLI, Goal Server & Standard Library

```bash
arche check file.arc [--spec spec.arc] [--json] [-I dir]      # Tier 0 + Tier 1 static check, counterexamples & score
arche certify file.arc [--spec spec.arc] [--timeout 5.0]      # Tier 2 SymPy/Z3 + conservation + SciPy certification
arche run file.arc entry_fn -i "l=1 m" [--max-steps 100000]   # pure-Rust execution of `fn` or `derive`
arche test file.arc --spec spec.arc [--json]                  # locked spec & property checks with shrunk counterexamples
arche goals file.arc [--spec spec.arc] [--certify] [--json]   # Lean-style remaining `derive` and obligation goals
arche serve --socket /tmp/arche.sock [--warm-sympy]           # persistent Unix-socket JSON-RPC 2.0 Goal Server
arche bench --steps 56 --seed 0 [--domains ...] [--json]      # 4-domain differentiable next-state benchmark
```

Connect from Python agents via `ArcheRpcClient("/tmp/arche.sock")` (`check`, `run`, `test`, `goals`, `certify`, `ping`).

**Standard Library (20 `.arc` modules in `stdlib/`):**

| Domain | Modules |
| :--- | :--- |
| Core | [core/traits.arc](stdlib/core/traits.arc) |
| Physics | [physics/diffusion.arc](stdlib/physics/diffusion.arc), [physics/mechanics.arc](stdlib/physics/mechanics.arc), [physics/thermodynamics.arc](stdlib/physics/thermodynamics.arc), [physics/fluids.arc](stdlib/physics/fluids.arc), [physics/electromagnetism.arc](stdlib/physics/electromagnetism.arc), [physics/optics_waves.arc](stdlib/physics/optics_waves.arc) |
| Chemistry | [chemistry/stoichiometry.arc](stdlib/chemistry/stoichiometry.arc), [chemistry/kinetics.arc](stdlib/chemistry/kinetics.arc) |
| Biology | [biology/kinetics.arc](stdlib/biology/kinetics.arc), [biology/population.arc](stdlib/biology/population.arc) |
| Mathematics | [math/algebra.arc](stdlib/math/algebra.arc), [math/calculus.arc](stdlib/math/calculus.arc), [math/linear.arc](stdlib/math/linear.arc), [math/probability.arc](stdlib/math/probability.arc) |
| Engineering | [engineering/circuits.arc](stdlib/engineering/circuits.arc), [engineering/heat_transfer.arc](stdlib/engineering/heat_transfer.arc), [engineering/statics.arc](stdlib/engineering/statics.arc) |
| Computer Science | [cs/algorithms.arc](stdlib/cs/algorithms.arc), [cs/numerical.arc](stdlib/cs/numerical.arc) |

## Repository Layout

- `crates/arche-core/` — Pure Rust (`#![forbid(unsafe_code)]`, `thiserror`, zero Python deps): parser, resolver, rational SI + STEM/closure typechecker, `spec` contracts, `derive` Tier-1 prover & property fuzzer, regime/diagram/stoichiometry checkers, fuel-capped runtime & numerical solvers.
- `crates/arche-py/` — Thin PyO3 + Maturin bridge (`arche._native`: `verify`, `verify_batch`, `verify_against_spec`, `verify_against_spec_batch`, `extract_contract_ir`, `check_contract`, `run`).
- `python/arche/` — `certification.py`, `scoring.py`, `goals.py`, `repl.py` / `repl_client.py`, `oracles/` (SymPy, optional Z3, conservation, SciPy), `sim/`, `env/` (224-family `MultiDomainCurriculum`, `CodeRepairEnv`, `NextStateEnv`, validators & leakage/contamination checks), `trainer/`, `cli.py`.
- `tests/` — 83 Rust integration tests (`crates/arche-core/tests/`) + 195 Python tests including the 19-subdomain scientific suite (`tests/scientific/`).

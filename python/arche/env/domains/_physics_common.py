"""Shared task/family builders, high-precision formatters, and vector/complex helpers for physics STEM packs.
Inputs: domain/subdomain metadata, `.arc` specs/expressions, values/units; outputs: `SpecTask`, `TaskFamily`, PyO3 dicts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task
from arche.env.task_types import Archetype, SpecTask, Split, TaskBuilder, TaskFamily

__all__ = ["DomainPack", "cplx_qty", "fmt10", "tol", "vec_qty"]


def fmt10(val: float) -> str:
    """Formats a float with 10 significant digits so concrete property targets avoid truncation drift."""
    return "0" if val == 0.0 else f"{val:.10g}"


def tol(val: float, *, floor: float = 1e-4, rel: float = 1e-4) -> str:
    """Computes a formatted absolute tolerance `max(floor, rel * |val|)` for concrete `.arc` properties."""
    return fmt(max(floor, rel * abs(val)), 4)


def vec_qty(values: Sequence[float], unit: str) -> dict[str, Any]:
    """Constructs a dimensioned PyO3 vector input dictionary `{'value': [...], 'unit': unit}`."""
    return {"value": [float(v) for v in values], "unit": unit}


def cplx_qty(re: float, im: float, unit: str) -> dict[str, Any]:
    """Constructs a dimensioned PyO3 complex input dictionary."""
    return {"kind": "Complex", "value": {"re": float(re), "im": float(im)}, "unit": unit}


class DomainPack:
    """Binds a `(domain, subdomain)` pair to concise constructors for derive, fn, model, and repair tasks."""

    def __init__(self, domain: str, subdomain: str) -> None:
        self.domain = domain
        self.subdomain = subdomain

    def task(
        self,
        family_id: str,
        archetype: Archetype,
        split: Split,
        idx: int,
        difficulty: int,
        prompt: str,
        spec_source: str,
        reference_source: str,
        *,
        starter_source: str | None = None,
        entry_fn: str | None = None,
        sample_inputs: dict[str, Any] | None = None,
        expected_output: Any | None = None,
        dummy_candidates: Sequence[str] = (),
        parameters: dict[str, Any] | None = None,
    ) -> SpecTask:
        """Builds a `SpecTask` stamped with this pack's `(domain, subdomain)`."""
        return make_task(
            family_id=family_id,
            domain=self.domain,
            subdomain=self.subdomain,
            archetype=archetype,
            split=split,
            instance_idx=idx,
            difficulty=difficulty,
            prompt=prompt,
            spec_source=spec_source,
            reference_source=reference_source,
            starter_source=starter_source,
            entry_fn=entry_fn,
            sample_inputs=sample_inputs,
            expected_output=expected_output,
            dummy_candidates=dummy_candidates,
            parameters=parameters,
        )

    def derive_task(
        self, family_id: str, split: Split, idx: int, difficulty: int, spec_name: str, fn_name: str,
        sig: str, requires: str, ensures: str, prop: str, steps: str, bad_steps: str, prompt: str,
        sample_inputs: dict[str, Any], expected: Any, params: dict[str, Any], *, is_repair: bool = False,
    ) -> SpecTask:
        """Builds a `derive_proof` or derive `bug_repair` task with locked spec, non-derive and 1-step definition dummies."""
        spec = (
            f"spec {spec_name} {{\n"
            f"  derive {sig} requires: {requires} ensures: result == {ensures};\n"
            f"  property: {prop};\n}}"
        )
        hdr = f"implements {spec_name};\nderive {sig} requires: {requires} ensures: result == {ensures}"
        ref = f"{hdr} {{\n{steps}\n}}"
        bad = f"{hdr} {{\n{bad_steps}\n}}"
        fn_dummy = f"implements {spec_name};\nfn {sig} {{ {ensures} }}"
        def_dummy = f"implements {spec_name};\nderive {sig} requires: {requires} {{\n  step ans = {ensures} by: definition;\n  conclude ans\n}}"
        return self.task(
            family_id, "bug_repair" if is_repair else "derive_proof", split, idx, difficulty, prompt, spec, ref,
            starter_source=bad if is_repair else None, entry_fn=fn_name, sample_inputs=sample_inputs,
            expected_output=expected, dummy_candidates=(fn_dummy, def_dummy) if is_repair else (bad, fn_dummy, def_dummy),
            parameters=params,
        )

    def model_task(
        self,
        family_id: str,
        split: Split,
        idx: int,
        difficulty: int,
        spec_name: str,
        field_src: str,
        sys_name: str,
        field_name: str,
        param_types: str,
        param_vals: str,
        eqs: str,
        invariants: str,
        prompt: str,
        bad_a: str,
        bad_b: str,
        params: dict[str, Any],
        *,
        is_repair: bool = False,
    ) -> SpecTask:
        """Builds a `physical_model` or model `bug_repair` task with locked `field`, `system`, and invariants."""
        spec = (
            f"spec {spec_name} {{\n{field_src}"
            f"  system {sys_name} : {field_name} {{ params: {param_types};\n{eqs}\n  }}\n"
            f"{invariants}\n}}"
        )
        ref = (
            f"implements {spec_name};\n{field_src}"
            f"system {sys_name} : {field_name} {{\n  params: {param_vals};\n{eqs}\n}}"
        )
        return self.task(
            family_id,
            "bug_repair" if is_repair else "physical_model",
            split,
            idx,
            difficulty,
            prompt,
            spec,
            ref,
            starter_source=bad_a if is_repair else None,
            dummy_candidates=(bad_b,) if is_repair else (bad_a, bad_b),
            parameters=params,
        )

    def fn_task(
        self,
        family_id: str,
        split: Split,
        idx: int,
        difficulty: int,
        spec_name: str,
        fn_name: str,
        sig: str,
        requires: str,
        ensures: str,
        prop: str,
        body: str,
        bad_a: str,
        bad_b: str,
        prompt: str,
        sample_inputs: dict[str, Any],
        expected: Any,
        params: dict[str, Any],
        *,
        is_repair: bool = False,
    ) -> SpecTask:
        """Builds a closed-form `fn_synthesis` or `bug_repair` task with locked spec (implicit `ensures` clause) and two wrong bodies."""
        ens_clause = ensures if any(op in ensures for op in ("==", "<=", ">=", "<", ">")) else f"result == {ensures}"
        spec = f"spec {spec_name} {{\n  fn {sig} requires: {requires} ensures: {ens_clause};\n  property: {prop};\n}}"
        mk = lambda b: f"implements {spec_name};\nfn {sig} {{ {b} }}"
        return self.task(
            family_id,
            "bug_repair" if is_repair else "fn_synthesis",
            split,
            idx,
            difficulty,
            prompt,
            spec,
            mk(body),
            starter_source=mk(bad_a) if is_repair else None,
            entry_fn=fn_name,
            sample_inputs=sample_inputs,
            expected_output=expected,
            dummy_candidates=(mk(bad_b),) if is_repair else (mk(bad_a), mk(bad_b)),
            parameters=params,
        )

    def fam(
        self,
        family_id: str,
        archetype: Archetype,
        difficulty: int,
        builder: TaskBuilder,
        *,
        eval_only: bool = False,
        description: str = "",
    ) -> TaskFamily:
        """Builds a `TaskFamily` stamped with this pack's `(domain, subdomain)`."""
        return make_family(
            family_id,
            self.domain,
            self.subdomain,
            archetype,
            difficulty,
            builder,
            eval_only=eval_only,
            description=description,
        )

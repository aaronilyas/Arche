"""Deterministic Lean-style goal-state extractor and actionable hint builder for Arche verification reports.
Inputs: `VerificationReportDict` and optional `Certification`; outputs: structured goal-state `dict`s and hints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from arche.certification import Certification
from arche.formatters import format_goals_text
from arche.scoring import score_verification

__all__ = ["diagnostic_hint", "extract_goals", "format_goals_text"]

_OBLIGATION_KIND_MAP: dict[str, str] = {
    "Ensures": "ensures", "Invariant": "invariant", "Regime": "regime", "Assumption": "assume",
    "Precondition": "requires", "DetailedBalance": "detailed_balance", "StoichiometryUnknown": "stoichiometry",
}

_CODE_HINTS: dict[str, str] = {
    "E0001": "Fix syntax near the highlighted span (check semicolons, braces, and clause keywords).",
    "E0002": "Check SI unit dimensions on both sides of the expression or return type.",
    "E0003": "Implement or declare the missing trait on the field/system.",
    "E0004": "Adjust parameters or preconditions so the `regime:` inequality holds in SI units.",
    "E0005": "Ensure connected diagram ports carry compatible types and units.",
    "E0006": "Strengthen `requires:`/`assume:` hypotheses or simplify the formula for the oracle.",
    "E0007": "Declare the missing symbol/unit or add the required `import`.",
    "E0008": "Rename or remove the duplicate definition.",
    "E0009": "Check operator arity, argument types, and constant exponents in the expression.",
    "E0010": "Connect or remove the dangling diagram port.",
    "E0011": "Adjust parameters to satisfy the `assume:` idealization boundary.",
    "E0012": "Verify the module path or pass `-I <dir>` for custom modules.",
    "E0013": "Align the expression type (`int`, `rat`, `complex`, `bool`, `scalar`, `List`) with its annotation.",
    "E0014": "Check runtime inputs, units, division by zero, or `--max-steps` loop fuel.",
    "E0015": "Balance element/charge stoichiometry across reactants and products.",
    "E0016": "Check reaction cycle equilibrium constants for detailed balance.",
    "E0017": "Satisfy the locked `spec` signature, clauses, and `ensures:`/`property:` assertions.",
    "E0018": "Fix the failing `derive` step or refine its `by:` justification (`definition`, `algebra`, `calculus`).",
}

_OBLIGATION_DIAG_CODES = ("E0004", "E0011", "E0015", "E0016", "E0017")


def _norm_span(span: Any) -> dict[str, Any] | None:
    if not isinstance(span, Mapping):
        return None
    s, e = span.get("start"), span.get("end")
    if not isinstance(s, Mapping) or not isinstance(e, Mapping):
        return None
    return {
        "start": {"offset": int(s.get("offset", 0)), "line": int(s.get("line", 0)), "column": int(s.get("column", 0))},
        "end": {"offset": int(e.get("offset", 0)), "line": int(e.get("line", 0)), "column": int(e.get("column", 0))},
    }


def _span_loc(span: Mapping[str, Any] | None) -> tuple[int | None, int | None, int]:
    start = span.get("start") if isinstance(span, Mapping) else None
    if not isinstance(start, Mapping):
        return None, None, -1
    line, col, off = start.get("line"), start.get("column"), start.get("offset", -1)
    return (int(line) if isinstance(line, int) else None, int(col) if isinstance(col, int) else None, int(off))


def _compact_ce(ce: Any) -> dict[str, Any] | None:
    if not isinstance(ce, Mapping):
        return None
    out: dict[str, Any] = {
        "inputs": dict(ce.get("inputs", {})),
        "clause": str(ce.get("clause", "")),
        "reason": str(ce.get("reason", "")),
    }
    for key in ("actual", "expected", "residual"):
        if key in ce and ce[key] is not None:
            out[key] = float(ce[key])
    if (span := _norm_span(ce.get("span"))) is not None:
        out["span"] = span
    return out


def diagnostic_hint(diag: Mapping[str, Any]) -> str:
    """Returns a concise, actionable fix hint for a single Arche diagnostic."""
    err = diag.get("error", {}) if isinstance(diag, Mapping) else {}
    code = str(err.get("code", ""))
    details = err.get("details", {}) if isinstance(err, Mapping) else {}
    if code == "E0017" and isinstance(details, Mapping):
        reason = str(details.get("reason", ""))
        if "counterexample" in reason or "falsified" in reason:
            return f"Fix implementation so it satisfies the spec on the failing counterexample: {reason}"
    return _CODE_HINTS.get(code, "Inspect the highlighted span and align types, units, and constraints.")


def _infer_spec_kind(target: str, reason: str) -> str:
    low_t, low_r = target.lower(), reason.lower()
    if "property" in low_t or "property " in low_r:
        return "property"
    for needle, tag in (
        ("postcondition", "ensures"), ("ensures", "ensures"), ("invariant", "invariant"),
        ("conservation", "conservation"), ("regime", "regime"), ("assume", "assume"),
    ):
        if needle in low_r:
            return tag
    return "spec_contract"


def _match_ce(counterexamples: Sequence[dict[str, Any]], clause: str, reason: str) -> dict[str, Any] | None:
    for ce in counterexamples:
        if clause and ce["clause"] == clause:
            return ce
    for ce in counterexamples:
        if ce["clause"] and ce["clause"] in reason:
            return ce
    return None


def _extract_derive_goals(steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    goals: list[dict[str, Any]] = []
    for step in steps:
        status = str(step.get("status", "Undecided"))
        if status == "Proved":
            continue
        span = _norm_span(step.get("span"))
        line, col, _ = _span_loc(span)
        goals.append({
            "derive_name": str(step.get("derive_name", "")), "step_index": int(step.get("step_index", 0)),
            "label": str(step.get("label", "")), "status": status, "text": str(step.get("text", "")),
            "justification": str(step.get("justification", "")), "tier": str(step.get("tier", "")),
            "reason": step.get("reason"), "span": span, "line": line, "column": col,
            "counterexample": _compact_ce(step.get("counterexample")),
        })
    return goals


def _make_ob(
    kind: str, status: str, target: str, text: str, reason: str, residual: float | None,
    raw_span: Any, ce: dict[str, Any] | None,
) -> dict[str, Any]:
    span = _norm_span(raw_span)
    line, col, _ = _span_loc(span)
    return {
        "kind": kind, "status": status, "target": target, "text": text, "reason": reason,
        "residual": residual, "span": span, "line": line, "column": col, "counterexample": ce,
    }


def _extract_obligations(
    report: Mapping[str, Any], certification: Certification | None, counterexamples: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    prop_assertions = {str(sp.get("assertion", "")) for sp in report.get("spec_properties", ()) if sp.get("assertion")}

    def push(entry: dict[str, Any]) -> None:
        _, _, off = _span_loc(entry.get("span"))
        key = (entry["kind"], entry["text"], off)
        if key not in seen:
            seen.add(key)
            items.append(entry)

    certs = certification.certificates if certification is not None else ()
    for idx, ob in enumerate(report.get("obligations", ())):
        raw_kind = str(ob.get("kind", ""))
        if raw_kind == "DeriveStep":
            continue
        text = str(ob.get("regime", "")).strip()
        is_prop = raw_kind == "Invariant" and (ob.get("field") == "property" or text in prop_assertions)
        kind = "property" if is_prop else _OBLIGATION_KIND_MAP.get(raw_kind, raw_kind.lower())
        cert = certs[idx] if idx < len(certs) else None
        if cert is not None and cert.passed:
            continue
        status = "open" if cert is None else ("refuted" if cert.message.startswith(("refuted", "inconsistent")) else "open")
        reason = "pending oracle verification" if cert is None else cert.message
        raw_span = (ob.get("span") if raw_kind in ("Ensures", "Invariant") else ob.get("regime_span")) or ob.get("span")
        push(_make_ob(kind, status, str(ob.get("function") or ob.get("system") or ""), text, reason, None if cert is None else cert.residual, raw_span, _match_ce(counterexamples, text, reason)))

    cons_certs = certification.conservation_certificates if certification is not None else ()
    for idx, bal in enumerate(report.get("conservation", ())):
        cert = cons_certs[idx] if idx < len(cons_certs) else None
        if cert is not None and cert.passed:
            continue
        target = f"{bal.get('diagram', '')}.{bal.get('node', '')}".strip(".")
        status = "open" if cert is None else ("refuted" if cert.message.startswith("refuted") else "open")
        reason = "pending conservation verification" if cert is None else cert.message
        push(_make_ob("conservation", status, target, str(bal.get("equation") or target), reason, None if cert is None else cert.residual, bal.get("span"), None))

    if certification is not None:
        for idx, sys_eq in enumerate(report.get("system_equations", ())):
            if idx < len(certification.consistency_certificates) and not (cert := certification.consistency_certificates[idx]).passed:
                status = "refuted" if cert.message.startswith(("refuted", "inconsistent")) else "open"
                text = "; ".join(str(e) for e in sys_eq.get("equations", ()))
                push(_make_ob("consistency", status, str(sys_eq.get("system", "")), text, cert.message, cert.residual, sys_eq.get("span"), None))

    for diag in report.get("diagnostics", ()):
        err = diag.get("error", {}) if isinstance(diag, Mapping) else {}
        code, msg = str(err.get("code", "")), str(err.get("message", ""))
        if code not in _OBLIGATION_DIAG_CODES:
            continue
        details = err.get("details", {}) if isinstance(err, Mapping) else {}
        if code == "E0004":
            kind, target, text, reason = "regime", "", str(details.get("regime") or msg), str(details.get("reason") or msg)
        elif code == "E0011":
            kind, target, text, reason = "assume", "", str(details.get("regime") or details.get("assumption") or msg), str(details.get("reason") or msg)
        elif code in ("E0015", "E0016"):
            kind = "conservation" if code == "E0015" else "detailed_balance"
            target = str(details.get("subject") or details.get("network") or "")
            text, reason = msg, msg
        else:
            target, reason = str(details.get("target") or details.get("spec") or ""), str(details.get("reason") or msg)
            kind = _infer_spec_kind(target, reason)
            ce = _match_ce(counterexamples, "", reason)
            text = ce["clause"] if ce is not None and ce["clause"] else reason
        push(_make_ob(kind, "refuted", target, text, reason, None, diag.get("span"), _match_ce(counterexamples, text, reason)))
    return items


def extract_goals(
    report: Mapping[str, Any],
    certification: Certification | None = None,
    *,
    threshold: float = 0.1,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Extracts a deterministic, LLM-friendly Lean-style goal state from a verification report and optional certification."""
    active_report = certification.report if (certification is not None and not report) else report
    if certification is not None:
        signal = score_verification(
            active_report, certification.certificates,
            conservation_certificates=certification.conservation_certificates,
            consistency_certificates=certification.consistency_certificates,
            threshold=threshold, weights=weights,
        )
        steps = certification.derive_certificates
    else:
        signal = score_verification(active_report, threshold=threshold, weights=weights)
        steps = tuple(active_report.get("derive_steps", ()))

    counterexamples = [c for raw in active_report.get("counterexamples", ()) if (c := _compact_ce(raw))]
    derive_goals = _extract_derive_goals(steps)
    obligations = _extract_obligations(active_report, certification, counterexamples)

    compact_diags: list[dict[str, Any]] = []
    for diag in active_report.get("diagnostics", ()):
        err = diag.get("error", {}) if isinstance(diag, Mapping) else {}
        span = _norm_span(diag.get("span"))
        line, col, _ = _span_loc(span)
        compact_diags.append({
            "code": str(err.get("code", "ERR")), "kind": str(err.get("kind", "")),
            "message": str(err.get("message", "")), "span": span, "line": line, "column": col,
            "hint": diagnostic_hint(diag),
        })

    refuted_derive = sum(1 for g in derive_goals if g["status"] == "Refuted")
    e0018_count = sum(1 for d in compact_diags if d["code"] == "E0018")
    refuted_count = (
        max(refuted_derive, e0018_count)
        + sum(1 for o in obligations if o["status"] == "refuted")
        + sum(1 for d in compact_diags if d["code"] not in (*_OBLIGATION_DIAG_CODES, "E0018"))
    )
    open_count = sum(1 for g in derive_goals if g["status"] != "Refuted") + sum(
        1 for o in obligations if o["status"] != "refuted"
    )
    static_status = str(active_report.get("status", "Rejected"))
    has_failure = (
        static_status not in ("Verified", "Conditional")
        or bool(compact_diags)
        or any(g["status"] == "Refuted" for g in derive_goals)
        or any(o["status"] == "refuted" for o in obligations)
    )
    has_open = bool(derive_goals) or bool(obligations) or (certification is not None and not certification.passed) or signal.total_error > 0.0
    status = "failed" if has_failure else ("open_goals" if has_open else "solved")

    hints: list[str] = []
    for d in compact_diags:
        if d["hint"] not in hints:
            hints.append(d["hint"])
    if status == "open_goals" and certification is None:
        hints.append("Run `arche goals --certify` to discharge open obligations with the Tier-2 SymPy/Z3 oracle.")

    return {
        "status": status, "static_status": static_status,
        "certified": None if certification is None else bool(certification.passed and status == "solved"),
        "reward": float(signal.reward), "total_error": float(signal.total_error),
        "breakdown": {k: float(v) for k, v in signal.breakdown.items()},
        "diagnostics": compact_diags, "derive_goals": derive_goals, "obligations": obligations,
        "counterexamples": counterexamples, "open_count": open_count, "refuted_count": refuted_count, "hints": hints,
    }

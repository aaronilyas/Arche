"""Formatting utilities for Arche SI dimensions, runtime values, diagnostics, and Lean-style goal states.
Inputs: `Dimension`, `RuntimeValueDict`, diagnostic dicts, or `GoalState` dicts; outputs: formatted text `str`s."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "format_counterexample",
    "format_diagnostics",
    "format_dimension",
    "format_goals_text",
    "format_runtime_value",
]

_BASE_UNITS = ("m", "kg", "s", "A", "K", "mol", "cd")


def format_dimension(exponents: Sequence[int | Sequence[int]] | None) -> str:
    """Formats an SI 7-exponent vector (including rational exponents) as a compact unit string."""
    if exponents is None:
        return "none"
    num: list[str] = []
    den: list[str] = []
    for u, raw in zip(_BASE_UNITS, exponents):
        n, d = (raw[0], raw[1]) if isinstance(raw, (list, tuple)) else (raw, 1)
        if n > 0:
            num.append(u if (n == 1 and d == 1) else f"{u}^{n}" if d == 1 else f"{u}^({n}/{d})")
        elif n < 0:
            den.append(u if (n == -1 and d == 1) else f"{u}^{-n}" if d == 1 else f"{u}^({-n}/{d})")
    if not num and not den:
        return "1"
    top = "*".join(num) if num else "1"
    return f"{top}/{'*'.join(den)}" if den else top


def format_runtime_value(val: Mapping[str, Any]) -> str:
    """Formats an Arche `RuntimeValueDict` (`Scalar`, `Int`, `Rat`, `Complex`, `Vector`, composite) cleanly."""
    kind = str(val.get("kind", ""))
    raw = val.get("value")
    dim = val.get("dimension")
    unit_suffix = f" [{format_dimension(dim)}]" if dim is not None else ""
    if kind == "Rat" and isinstance(raw, (list, tuple)) and len(raw) == 2:
        return f"{raw[0]}/{raw[1]}"
    if kind == "Complex" and isinstance(raw, Mapping):
        re_v, im_v = raw.get("re", 0.0), raw.get("im", 0.0)
        sign = "+" if float(im_v) >= 0.0 else "-"
        return f"({re_v} {sign} {abs(float(im_v))}i){unit_suffix}"
    if kind == "Tuple" and isinstance(raw, list):
        return "(" + ", ".join(format_runtime_value(x) if isinstance(x, Mapping) else str(x) for x in raw) + ")"
    if kind == "List" and isinstance(raw, list):
        return "[" + ", ".join(format_runtime_value(x) if isinstance(x, Mapping) else str(x) for x in raw) + "]"
    if kind == "Struct" and isinstance(raw, Mapping):
        fields = ", ".join(f"{k}: {format_runtime_value(v) if isinstance(v, Mapping) else v}" for k, v in raw.items())
        return f"{val.get('type', 'Struct')} {{ {fields} }}"
    if kind == "Enum":
        head = f"{val.get('type', 'Enum')}::{val.get('variant', '')}"
        if isinstance(raw, list) and raw:
            args = ", ".join(format_runtime_value(x) if isinstance(x, Mapping) else str(x) for x in raw)
            return f"{head}({args})"
        return head
    return f"{raw}{unit_suffix}"


def format_counterexample(ce: Mapping[str, Any]) -> str:
    """Formats a minimal shrunk counterexample into a single-line human/LLM summary."""
    parts = [f"inputs={ce.get('inputs', {})}", f"clause=`{ce.get('clause', '')}`"]
    for key in ("actual", "expected", "residual"):
        if key in ce and ce[key] is not None:
            parts.append(f"{key}={ce[key]:.6g}")
    if ce.get("reason"):
        parts.append(str(ce["reason"]))
    return " | ".join(parts)


def format_diagnostics(diagnostics: Sequence[Mapping[str, Any]]) -> list[str]:
    """Formats raw or compact diagnostic dicts into indented one-line strings."""
    lines: list[str] = []
    for diag in diagnostics:
        if "error" in diag and isinstance(diag["error"], Mapping):
            err = diag["error"]
            start = diag.get("span", {}).get("start", {}) if isinstance(diag.get("span"), Mapping) else {}
            loc = f"{start.get('line', '?')}:{start.get('column', '?')}"
            lines.append(f"  [{err.get('code', 'ERR')}] {loc} {err.get('kind', '')}: {err.get('message', '')}")
        else:
            loc = f"{diag.get('line', '?')}:{diag.get('column', '?')}"
            lines.append(f"  [{diag.get('code', 'ERR')}] {loc} {diag.get('kind', '')}: {diag.get('message', '')}")
    return lines


def format_goals_text(goal_state: Mapping[str, Any], *, filename: str | None = None) -> str:
    """Formats a `GoalState` dict into a concise Lean-style text view for humans and LLMs."""
    label = filename or str(goal_state.get("file") or "<memory>")
    lines = [
        f"{label}: {goal_state['status']} (static={goal_state['static_status']}, "
        f"error={goal_state['total_error']:.4f}, reward={goal_state['reward']:.4f}, "
        f"open={goal_state['open_count']}, refuted={goal_state['refuted_count']})"
    ]
    for diag in goal_state.get("diagnostics", ()):
        loc = f"{diag.get('line', '?')}:{diag.get('column', '?')}"
        lines.append(f"  [diag {diag['code']}] {loc} {diag['kind']}: {diag['message']}")
    for step in goal_state.get("derive_goals", ()):
        loc = f"{step.get('line', '?')}:{step.get('column', '?')}"
        reason = f" — {step['reason']}" if step.get("reason") else ""
        lines.append(f"  [derive:{step['status']}] {loc} {step['derive_name']}#{step['step_index']}: {step['text']}{reason}")
        if step.get("counterexample"):
            lines.append(f"    counterexample: {format_counterexample(step['counterexample'])}")
    for ob in goal_state.get("obligations", ()):
        loc = f"{ob.get('line', '?')}:{ob.get('column', '?')}"
        tgt = f"{ob['target']} " if ob.get("target") else ""
        lines.append(f"  [{ob['kind']}:{ob['status']}] {loc} {tgt}{ob['text']} — {ob['reason']}")
        if ob.get("counterexample"):
            lines.append(f"    counterexample: {format_counterexample(ob['counterexample'])}")
    nonzero = {k: round(v, 4) for k, v in goal_state.get("breakdown", {}).items() if v > 0.0}
    if nonzero:
        lines.append(f"  breakdown: {nonzero}")
    for hint in goal_state.get("hints", ()):
        lines.append(f"  hint: {hint}")
    return "\n".join(lines)

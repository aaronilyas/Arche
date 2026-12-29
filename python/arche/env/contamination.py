"""Deterministic n-gram contamination detector and re-exported split-leakage verifier for Arche curricula.
Inputs: prompt lists, benchmark JSONL paths/dicts, train/eval `SpecTask` sequences; outputs: `ContaminationReport`, `SplitLeakageReport`."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arche.env.split_leakage import SplitLeakageReport, check_split_leakage, normalize_text

__all__ = [
    "ContaminationMatch",
    "ContaminationReport",
    "SplitLeakageReport",
    "char_ngrams",
    "check_benchmark_contamination",
    "check_split_leakage",
    "load_benchmark_prompts",
    "normalize_text",
    "word_ngrams",
]

_PROMPT_KEYS: tuple[str, ...] = ("prompt", "question", "text", "problem", "input")


@dataclass(frozen=True)
class ContaminationMatch:
    """One detected text or n-gram overlap between a curriculum prompt and a benchmark item."""

    benchmark: str
    kind: str
    overlap: str
    prompt_index: int
    benchmark_index: int


@dataclass(frozen=True)
class ContaminationReport:
    """Summary of exact, word n-gram, and character n-gram overlap against benchmark suites."""

    prompts_checked: int
    benchmarks_checked: dict[str, int]
    exact_matches: tuple[ContaminationMatch, ...]
    word_5gram_matches: tuple[ContaminationMatch, ...]
    word_8gram_matches: tuple[ContaminationMatch, ...]
    char_ngram_matches: tuple[ContaminationMatch, ...]

    @property
    def clean(self) -> bool:
        return not (self.exact_matches or self.word_8gram_matches or self.char_ngram_matches)

    @property
    def strict_clean(self) -> bool:
        return self.clean and not self.word_5gram_matches


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Extracts the set of contiguous word n-grams from normalized `text`."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def char_ngrams(text: str, n: int) -> set[str]:
    """Extracts the set of contiguous character n-grams from normalized `text`."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    norm = normalize_text(text)
    if len(norm) < n:
        return set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _extract_prompt_record(record: Any) -> str | None:
    if isinstance(record, str):
        return record
    if isinstance(record, Mapping):
        for key in _PROMPT_KEYS:
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return None


def _load_jsonl(path: Path) -> list[str]:
    prompts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(f"{path}:{lineno}: {exc.msg}", exc.doc, exc.pos) from exc
            item = _extract_prompt_record(parsed)
            if item is not None:
                prompts.append(item)
    return prompts


def load_benchmark_prompts(
    source: str | os.PathLike[str] | Sequence[str] | Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Loads benchmark prompts from a directory of `.jsonl` files, a single `.jsonl` file, a list, or a mapping."""
    if isinstance(source, Mapping):
        out: dict[str, list[str]] = {}
        for k, v in source.items():
            if isinstance(v, (str, bytes)):
                raise ValueError(f"benchmark {k!r} must map to a sequence of prompt strings, not bare {type(v).__name__}")
            out[str(k)] = [str(p) for p in v]
        return out
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            files = sorted(path.glob("*.jsonl"))
            if not files:
                raise ValueError(f"benchmark directory contains no .jsonl files: {path}")
            return {p.stem: _load_jsonl(p) for p in files}
        if path.is_file():
            return {path.stem: _load_jsonl(path)}
        raise FileNotFoundError(f"benchmark path does not exist: {path}")
    return {"benchmark": [str(p) for p in source]}


def check_benchmark_contamination(
    prompts: Sequence[str],
    benchmarks: str | os.PathLike[str] | Sequence[str] | Mapping[str, Sequence[str]],
    *,
    char_n: int = 35,
    max_matches_per_kind: int = 50,
) -> ContaminationReport:
    """Checks `prompts` against benchmark prompt sets using normalized exact, 5/8 word n-gram, and char n-gram overlap."""
    bench_map = load_benchmark_prompts(benchmarks)

    exact_idx: dict[str, tuple[str, int]] = {}
    w5_idx: dict[tuple[str, ...], tuple[str, int]] = {}
    w8_idx: dict[tuple[str, ...], tuple[str, int]] = {}
    char_idx: dict[str, tuple[str, int]] = {}

    for bname, bprompts in bench_map.items():
        for b_i, btext in enumerate(bprompts):
            norm = normalize_text(btext)
            if norm:
                exact_idx.setdefault(norm, (bname, b_i))
            for ng in word_ngrams(btext, 5):
                w5_idx.setdefault(ng, (bname, b_i))
            for ng in word_ngrams(btext, 8):
                w8_idx.setdefault(ng, (bname, b_i))
            for cg in char_ngrams(btext, char_n):
                char_idx.setdefault(cg, (bname, b_i))

    exact_hits: list[ContaminationMatch] = []
    w5_hits: list[ContaminationMatch] = []
    w8_hits: list[ContaminationMatch] = []
    char_hits: list[ContaminationMatch] = []

    for p_i, ptext in enumerate(prompts):
        norm = normalize_text(ptext)
        if norm in exact_idx and len(exact_hits) < max_matches_per_kind:
            bname, b_i = exact_idx[norm]
            exact_hits.append(ContaminationMatch(bname, "exact", norm[:80], p_i, b_i))
        if len(w5_hits) < max_matches_per_kind:
            for ng in word_ngrams(ptext, 5):
                if ng in w5_idx:
                    bname, b_i = w5_idx[ng]
                    w5_hits.append(ContaminationMatch(bname, "word_5gram", " ".join(ng), p_i, b_i))
                    break
        if len(w8_hits) < max_matches_per_kind:
            for ng in word_ngrams(ptext, 8):
                if ng in w8_idx:
                    bname, b_i = w8_idx[ng]
                    w8_hits.append(ContaminationMatch(bname, "word_8gram", " ".join(ng), p_i, b_i))
                    break
        if len(char_hits) < max_matches_per_kind:
            for cg in char_ngrams(ptext, char_n):
                if cg in char_idx:
                    bname, b_i = char_idx[cg]
                    char_hits.append(ContaminationMatch(bname, f"char_{char_n}gram", cg, p_i, b_i))
                    break

    return ContaminationReport(
        prompts_checked=len(prompts),
        benchmarks_checked={k: len(v) for k, v in bench_map.items()},
        exact_matches=tuple(exact_hits),
        word_5gram_matches=tuple(w5_hits),
        word_8gram_matches=tuple(w8_hits),
        char_ngram_matches=tuple(char_hits),
    )

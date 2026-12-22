"""Joins `.arc` files into one program, as the language has no imports.
Inputs: file paths (`str | os.PathLike[str]`); output: source `str`."""

from __future__ import annotations

import os
from pathlib import Path


def load(*paths: str | os.PathLike[str]) -> str:
    """Joins the files at `paths`. Put the main file first and the libraries it uses after it: the order of
    declarations is irrelevant, and this way line numbers in diagnostics are those of the main file."""
    return "\n".join(Path(path).read_bytes().decode("utf-8") for path in paths)

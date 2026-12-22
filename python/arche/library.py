"""Location of the bundled standard library, and joining of `.arc` files into one program.
Inputs: file paths (`str | os.PathLike[str]`); outputs: source `str`, and the search path `STDLIB` (`Path`)."""

from __future__ import annotations

import os
import re
from pathlib import Path

_IMPORT = re.compile(rb"^[ \t]*import\s+([^;/]+);", re.MULTILINE)


def _find_stdlib() -> Path:
    """Installed, `stdlib/` lies next to the package; in the repository, next to `python/`."""
    installed, repository = (parent / "stdlib" for parent in Path(__file__).resolve().parents[1:3])
    return installed if (installed / "core/traits.arc").is_file() else repository


# The last search path of `verify`, `verify_batch`, and `run`.
STDLIB = _find_stdlib()


def load(*paths: str | os.PathLike[str]) -> str:
    """Joins the files at `paths`. Put the main file first and the libraries it uses after it: the order of
    declarations is irrelevant, and this way line numbers in diagnostics are those of the main file.

    An `import` of a module that is itself among `paths` is blanked out, as it would declare everything twice.
    With imports and search paths, joining files is rarely necessary."""
    modules = [Path(path).with_suffix("").parts for path in paths]

    def blank(match: re.Match[bytes]) -> bytes:
        name = tuple(part.strip() for part in match[1].decode("utf-8").split("::"))
        joined = any(module[-len(name) :] == name for module in modules)
        # Keeps all offsets, lines, and columns.
        return re.sub(rb"[^\n]", b" ", match[0]) if joined else match[0]

    return "\n".join(_IMPORT.sub(blank, Path(path).read_bytes()).decode("utf-8") for path in paths)

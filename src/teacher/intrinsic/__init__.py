"""Intrinsic evals: one component of the walk-spine pipeline each, against user-checked gold in evals/gold/<paper>/.
Each module has `run(gold, llm, repeat) -> list[Row]`; `teacher intrinsic <name>` prints the rows as a table."""

import json
from dataclasses import dataclass
from pathlib import Path

from teacher.paper import Section, from_mineru


@dataclass
class Row:
    check: str  # what is measured, e.g. "recall (required steps)"
    value: str  # e.g. "0.91 ± 0.05" over repeats
    target: str  # e.g. ">= 0.9"
    ok: bool
    details: str = ""  # goes to the details file, not the table


def sections(gold: Path) -> list[Section]:
    """Every section with blocks, in paper order, from the gold folder's parse."""
    return [s for t in from_mineru(json.loads((gold / "structure.json").read_text()))[1] for s in t.walk() if s.blocks]  # fmt: skip


def load(gold: Path, name: str, default=None):
    """<gold>/<name>.json; `default` if it is missing and a default is given."""
    f = gold / f"{name}.json"
    return json.loads(f.read_text()) if default is None or f.exists() else default


def spread(xs: list[float]) -> str:
    """Mean ± half the range, e.g. '0.91 ± 0.05'."""
    return f"{sum(xs) / len(xs):.2f} ± {(max(xs) - min(xs)) / 2:.2f}"

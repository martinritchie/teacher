"""`teacher intrinsic <eval>`: one component of the walk-spine pipeline against user-checked gold (docs/spine.md)."""

import importlib
import time
from pathlib import Path

import typer

from teacher.llm import start_trace
from teacher.servers import serve_script_model
from teacher.settings import SCRIPT_MODEL

EVALS = ["walk", "lookup", "writer", "coverage"]


def intrinsic(
    name: str = typer.Argument(..., help=f"One of {', '.join(EVALS)}"),
    gold: Path = typer.Option(Path("evals/gold/bs-roformer"), help="Gold folder"),
    repeat: int = typer.Option(3, help="Runs of the component, for the spread"),
    model: str = typer.Option(SCRIPT_MODEL, help="Model under test, also the judge"),
    server: str = typer.Option(
        None, help="URL of a running `teacher serve`; skips starting vLLM"
    ),  # fmt: skip
    out: Path = typer.Option(Path("out/intrinsic"), help="Output directory"),
):
    """Print a pass/fail table for one component; details in <out>/<eval>-<time>.md."""
    if name not in EVALS:
        raise typer.BadParameter(f"choose one of {EVALS}")
    out.mkdir(parents=True, exist_ok=True)
    stem, began = out / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}", time.monotonic()
    start_trace(stem.with_suffix(".trace.jsonl"))
    with serve_script_model(model, out / "model.log", server) as llm:
        rows = importlib.import_module(f"teacher.intrinsic.{name}").run(
            gold, llm, repeat
        )
    table = [f"{'check':40} {'value':16} {'target':10} ok", *(f"{r.check[:40]:40} {r.value:16} {r.target:10} {'PASS' if r.ok else 'FAIL'}" for r in rows)]  # fmt: skip
    table.append(f"{name}: {'PASS' if all(r.ok for r in rows) else 'FAIL'}, {repeat} runs, {time.monotonic() - began:.0f}s")  # fmt: skip
    stem.with_suffix(".md").write_text("\n\n".join(["```", *table, "```", *(f"## {r.check}\n\n{r.details}" for r in rows if r.details)]) + "\n")  # fmt: skip
    typer.echo("\n".join(table) + f"\n\nDetails in {stem}.md")

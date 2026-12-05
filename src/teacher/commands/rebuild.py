"""`teacher rebuild`: could a listener write the forward pass, in order, from the episode alone? A listener model
rebuilds the inference and training steps from each script's method chapters; the walk eval's matcher pairs them
one-to-one with the gold walk's steps (<gold>/walk.json), per phase."""

import time
from pathlib import Path

import typer
from pydantic import BaseModel
from pydantic_ai.models import Model

from teacher.coverage import present
from teacher.intrinsic import load, spread
from teacher.intrinsic.walk import NONE, match, one_to_one, order
from teacher.llm import agent, ask, parallel, start_trace
from teacher.servers import serve_script_model
from teacher.settings import JUDGE_MODEL
from teacher.walk import Step

PHASES = ("inference", "training")


class Said(BaseModel):
    name: str
    does: str
    input: str = ""
    output: str = ""


class Rebuilt(BaseModel):
    inference: list[Said]
    training: list[Said]


_listener = agent("judge/rebuild", Rebuilt, thinks=True)


def listen(method: str, llm: Model) -> list[Step]:
    """The steps the listener rebuilds from the method chapters, ids i1.. then t1.. (none if its reply is invalid)."""
    said = ask(_listener, llm, Rebuilt(inference=[], training=[]), episode=method)
    return [Step(id=f"{p[0]}{k}", phase=p, anchors=[], **s.model_dump()) for p in PHASES for k, s in enumerate(getattr(said, p), start=1)]  # fmt: skip


def score(rebuilt: list[Step], golds: dict, llm: Model) -> tuple[list[float], str]:
    """Inference recall, training recall (required gold steps), order and step count; and the listing with its match table."""
    want = [g | {"phase": p} for p in PHASES for g in golds[p]]
    picks = parallel(lambda g: (lambda ss: match(g, ss, llm) if ss else NONE)([s for s in rebuilt if s.phase == g["phase"]]), want)  # fmt: skip
    matched, by, at = one_to_one(picks)[0], {s.id: s for s in rebuilt}, {s.id: k for k, s in enumerate(rebuilt)}  # fmt: skip
    hit = dict(zip((g["id"] for g in want), matched))
    recall = [sum(hit[g["id"]] is not None for g in golds[p] if not g.get("optional")) / max(1, sum(not g.get("optional") for g in golds[p])) for p in PHASES]  # fmt: skip
    listing = "\n".join(f"{k}. {s.id} {s.name}: {s.does}" + (f" ({s.input} -> {s.output})" if s.input or s.output else "") for k, s in enumerate(rebuilt, start=1))  # fmt: skip
    table = "\n".join(f"| {g['id']} {g['name']}{' (optional)' if g.get('optional') else ''} | {m and f'{m} {by[m].name}' or '-'} |" for g, m in zip(want, matched))  # fmt: skip
    return [*recall, order([[at.get(hit[g["id"]]) for g in golds[p]] for p in PHASES]), len(rebuilt)], f"{listing}\n\n| gold | rebuilt |\n|---|---|\n{table}"  # fmt: skip


def depth(
    method: str, golds: dict, details: dict, llm: Model
) -> tuple[list[float], str]:
    """The fraction of gold implementation details (<gold>/details.json) the method chapters say, per phase, and
    of the gold steps' reasons (`why`); and a table of what was missed."""
    asks = [(p, g["id"], "detail", f"A detail of how the step '{g['name']}' works: {d}") for p in PHASES for g in golds[p] for d in details.get(g["id"], [])]  # fmt: skip
    asks += [(p, g["id"], "why", f"Why the step '{g['name']}' is needed: {g['why']}") for p in PHASES for g in golds[p] if g.get("why")]  # fmt: skip
    said = parallel(lambda a: present(a[3], method, llm, votes=3)[0], asks)
    rate = lambda f: sum(y for a, y in zip(asks, said) if f(a)) / max(1, sum(map(f, asks)))  # noqa: E731  # fmt: skip
    missed = "\n".join(f"- {i} {kind}: {item.split(': ', 1)[1]}" for (_, i, kind, item), y in zip(asks, said) if not y)  # fmt: skip
    return [rate(lambda a: a[0] == "inference" and a[2] == "detail"), rate(lambda a: a[0] == "training" and a[2] == "detail"), rate(lambda a: a[2] == "why")], f"Missed:\n\n{missed}"  # fmt: skip


def rebuild(
    scripts: list[Path] = typer.Argument(..., help="Episode scripts (.md)"),
    gold: Path = typer.Option(
        Path("evals/gold/bs-roformer"), help="Gold folder with walk.json"
    ),  # fmt: skip
    repeat: int = typer.Option(3, help="Rebuilds per script"),
    server: str = typer.Option(
        None, help="URL of a running `teacher serve`; skips starting vLLM"
    ),  # fmt: skip
    out: Path = typer.Option(Path("out/rebuild"), help="Output directory"),
):
    """Print inference recall, training recall, order and step count per script (mean ± spread over repeats), and
    depth: the fraction of gold implementation details and reasons the script says; details in <out>/<time>.md."""
    golds, details = load(gold, "walk"), load(gold, "details", {})
    out.mkdir(parents=True, exist_ok=True)
    stamp, began = time.strftime("%Y%m%d-%H%M%S"), time.monotonic()
    start_trace(out / f"{stamp}.trace.jsonl")
    methods = [s.read_text().split("## Contributions", 1)[-1].split("\n## ", 1)[-1] for s in scripts]  # fmt: skip
    with serve_script_model(JUDGE_MODEL, out / "judge-model.log", server) as llm:
        rebuilt = parallel(lambda m: listen(m, llm), [m for m in methods for _ in range(repeat)])  # fmt: skip
        scored = parallel(lambda r: score(r, golds, llm), rebuilt)
        deep = parallel(lambda m: depth(m, golds, details, llm), methods)
    rows = [f"{'script':36} {'inference':>11} {'training':>11} {'order':>11} {'steps':>12} {'depth inf':>9} {'depth tr':>9} {'why':>5}"]  # fmt: skip
    report = []
    for k, s in enumerate(scripts):
        runs = scored[k * repeat : (k + 1) * repeat]
        cols = [spread(list(c)) for c in zip(*(m for m, _ in runs))]
        rows.append(f"{f'{s.parent.name}/{s.stem}'[-36:]:36} {cols[0]:>11} {cols[1]:>11} {cols[2]:>11} {cols[3]:>12} {deep[k][0][0]:>9.2f} {deep[k][0][1]:>9.2f} {deep[k][0][2]:>5.2f}")  # fmt: skip
        report += [f"## {s}", deep[k][1], *(f"### Rebuild {r + 1}\n\n{d}" for r, (_, d) in enumerate(runs))]  # fmt: skip
    rows.append(f"rebuilt by {JUDGE_MODEL} against {gold}, {repeat} rebuilds each, {time.monotonic() - began:.0f}s")  # fmt: skip
    (out / f"{stamp}.md").write_text("\n\n".join(["```", *rows, "```", *report]) + "\n")
    typer.echo("\n".join(rows) + f"\n\nDetails in {out / stamp}.md")

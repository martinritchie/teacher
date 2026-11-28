"""`teacher recall`: does an episode leave the listener with the shape of the method? A listener model retells the
method from the whole script in a few sentences; the judge checks each of the paper's key ideas (evals/recall.json)
against the method chapters (said, every detail) and against the retelling (kept, its main point: a retelling
is a summary). An idea said but not kept is buried."""

import json
import time
from pathlib import Path

import typer

from teacher.judge import judge
from teacher.llm import agent, ask, parallel, start_trace
from teacher.servers import serve_script_model
from teacher.settings import JUDGE_MODEL
from teacher.tts import NUMBER

_listener = agent("judge/recall")


def recall(
    scripts: list[Path] = typer.Argument(
        None, help="Episode scripts (.md); default every episodes/<key>.md in --ideas"
    ),
    ideas: Path = typer.Option(
        Path("evals/recall.json"), help="JSON: script file stem -> list of key ideas"
    ),
    repeat: int = typer.Option(3, help="Retellings per script"),
    server: str = typer.Option(
        None, help="URL of a running `teacher serve`; skips starting vLLM"
    ),
    out: Path = typer.Option(Path("out/recall"), help="Output directory"),
):
    """Print kept / said / buried per script, with how heavy the method chapters are; details in <out>/<time>.md."""
    key_ideas = json.loads(ideas.read_text())
    scripts = scripts or [Path(f"episodes/{k}.md") for k in key_ideas]
    out.mkdir(parents=True, exist_ok=True)
    stamp, began = time.strftime("%Y%m%d-%H%M%S"), time.monotonic()
    start_trace(out / f"{stamp}.trace.jsonl")
    texts = [s.read_text() for s in scripts]
    methods = [t.split("## Contributions", 1)[-1].split("\n## ", 1)[-1] for t in texts]
    with serve_script_model(JUDGE_MODEL, out / "judge-model.log", server) as llm:
        tells = parallel(lambda t: ask(_listener, llm, "", episode=t), [t for t in texts for _ in range(repeat)])  # fmt: skip
        pairs = [(i, m) for s, m in zip(scripts, methods) for i in key_ideas[s.stem]]
        pairs += [(i, t) for k, s in enumerate(scripts) for t in tells[k * repeat : (k + 1) * repeat] for i in key_ideas[s.stem]]  # fmt: skip
        said = sum(
            len(key_ideas[s.stem]) for s in scripts
        )  # the first pairs: ideas against the method chapters
        verdicts = parallel(lambda k: judge(*pairs[k], llm, gist=k >= said)[0] == "stated", range(len(pairs)))  # fmt: skip
    said_all, kept_all = (
        verdicts[: (n := sum(len(key_ideas[s.stem]) for s in scripts))],
        verdicts[n:],
    )
    rows = [
        f"{'script':28} kept   said  buried  method words  numbers  /100w",
    ]
    report, a, b = [], 0, 0
    for k, (s, m) in enumerate(zip(scripts, methods)):
        todo = key_ideas[s.stem]
        said = said_all[a : a + len(todo)]
        kept = [
            kept_all[b + r * len(todo) : b + (r + 1) * len(todo)] for r in range(repeat)
        ]
        a, b = a + len(todo), b + repeat * len(todo)
        mean = sum(map(sum, kept)) / repeat
        buried = sum(x and not y for r in kept for x, y in zip(said, r)) / repeat
        words, numbers = len(m.split()), len(NUMBER.findall(m))
        rows.append(f"{s.stem[:28]:28} {mean:4.1f}/{len(todo):<2} {sum(said):2}/{len(todo):<2} {buried:6.1f}  {words:12}  {numbers:7}  {100 * numbers / max(words, 1):5.1f}")  # fmt: skip
        report += [f"## {s.stem}", *(f"- said {'yes' if x else 'no '}, kept {sum(r[j] for r in kept)}/{repeat}: {i}" for j, (i, x) in enumerate(zip(todo, said))),  # fmt: skip
                   *(f"### Retelling {r + 1}\n\n{t}" for r, t in enumerate(tells[k * repeat : (k + 1) * repeat]))]  # fmt: skip
    rows.append(
        f"judged by {JUDGE_MODEL}, {repeat} retellings each, {time.monotonic() - began:.0f}s"
    )
    (out / f"{stamp}.md").write_text("\n\n".join(["```", *rows, "```", *report]) + "\n")
    typer.echo("\n".join(rows) + f"\n\nDetails in {out / stamp}.md")

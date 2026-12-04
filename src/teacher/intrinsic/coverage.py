"""The coverage check against a complete gold script (script.json): no false flags on complete segments, and
catches when a key's sentences are deleted, when a step is checked against a neighbour's segment, and (code
only) when a segment is dropped."""

import re
from pathlib import Path
from types import SimpleNamespace

from teacher.coverage import check, items, present, structure_problems
from teacher.intrinsic import Row, load, sections, spread
from teacher.llm import parallel
from teacher.walk import Step

VOTES = 3  # calls per item; the majority decides, as in production


def without(text: str, phrases: list[str]) -> str:
    """The text with every sentence that holds one of the phrases deleted."""
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if not any(p in s for p in phrases))  # fmt: skip


def run(gold: Path, llm, repeat: int) -> list[Row]:
    walk, script = load(gold, "walk"), load(gold, "script")
    steps, text = [Step(**d, phase=p) for p in ("inference", "training") for d in walk[p]], {e["step"]: e["text"] for e in script}  # fmt: skip
    trigger = {e["step"]: e["keys"] for e in script}
    cut = [(s, k, without(text[s.id], trigger[s.id][k])) for s in steps for k in s.key]  # fmt: skip
    words = lambda s: set(re.findall(r"[a-z]+", s.does.lower()))  # noqa: E731
    nxt = {
        s.id: max(
            (o for o in steps if o.id != s.id), key=lambda o: len(words(s) & words(o))
        )
        for s in steps
    }  # most similar other step
    flags, keys, swaps, d1, d2, d3 = [], [], [], [], [], []
    for r in range(1, repeat + 1):
        full = parallel(lambda s: check(s, text[s.id], llm, VOTES), steps)
        found = parallel(lambda c: present(items(c[0])[3 + c[0].key.index(c[1])][0], c[2], llm, VOTES), cut)  # fmt: skip
        swapped = parallel(
            lambda s: [
                (p, *present(i, text[nxt[s.id].id], llm, VOTES))
                for i, p in items(s)[:3]
            ],
            steps,
        )  # input, does, output only
        flags.append(sum(not ok for f in full for _, ok, _ in f) / sum(map(len, full)))
        keys.append(sum(not ok for ok, _ in found) / len(found))
        swaps.append(sum(any(not ok for _, ok, _ in f) for f in swapped) / len(steps))
        d1 += [f"- run {r}, {s.id} complete, flagged: {p} (quote: {q!r})" for s, f in zip(steps, full) for p, ok, q in f if not ok]  # fmt: skip
        d2 += [f"- run {r}, {s.id} key {k!r} removed, missed; quote: {q!r}" for (s, k, _), (ok, q) in zip(cut, found) if ok]  # fmt: skip
        d3 += [f"- run {r}, {s.id} against {nxt[s.id].id}'s segment, nothing flagged; quotes: {[q for _, _, q in f]}" for s, f in zip(steps, swapped) if all(ok for _, ok, _ in f)]  # fmt: skip
    blocks = {b.anchor: b for sec in sections(gold) for b in sec.blocks}
    by_step = {s.id: [blocks[a] for a in s.anchors if a in blocks] for s in steps}
    segs, source = [SimpleNamespace(**e) for e in script], (gold / "paper.md").read_text()  # fmt: skip
    clean = structure_problems(steps, segs, by_step, source)
    caught = [f"Step {s.id} has no segment." in structure_problems(steps, [g for g in segs if g.step != s.id], by_step, source) for s in steps]  # fmt: skip
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return [Row("false-flag rate, complete segments", spread(flags), "<= 0.1", mean(flags) <= 0.1, "\n".join(d1)),
            Row("catch rate, removed keys", spread(keys), ">= 0.9", mean(keys) >= 0.9, "\n".join(d2)),
            Row("catch rate, removed steps", spread(swaps), "1.0", mean(swaps) == 1, "\n".join(d3)),
            Row("structure catches dropped segment", f"{mean(caught):.2f}", "1.0", all(caught) and not clean, "\n".join(f"- complete script: {p}" for p in clean))]  # fmt: skip

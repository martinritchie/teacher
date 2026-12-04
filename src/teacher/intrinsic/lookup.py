"""The lookup alone (lookup.py): the gold walk's steps against evals/gold/<paper>/lookup.json, {step id: {"must":
[...], "ok": [...]}}. Every section is passed (no tagger, so runs differ only by the model's yes/no answers). Must-recall is
also measured with the step's own anchors removed, since they are often the must blocks themselves."""

from pathlib import Path

from pydantic_ai.models import Model

from teacher.intrinsic import Row, load, sections, spread
from teacher.llm import parallel
from teacher.lookup import (
    MAX_LOOKUP_TOKENS,
    candidates,
    covers,
    found,
    index,
    sources,
    terms,
    tokens,
)


def run(gold: Path, llm: Model, repeat: int) -> list[Row]:
    from teacher.walk import Step

    paper, want = sections(gold), load(gold, "lookup")
    steps = [Step.model_validate(s | {"phase": p}) for p in ("inference", "training") for s in load(gold, "walk")[p] if s["id"] in want]  # fmt: skip
    must = [set(want[s.id]["must"]) for s in steps]
    fine = [m | set(want[s.id]["ok"]) for s, m in zip(steps, must)]
    recall, alone, precision, picks, followers, mean, top, keyed, every, gold_keys, details = [], [], [], [], [], [], [], [], [], [], []  # fmt: skip
    calls = [len(candidates(s, paper)) + len(s.anchors) for s in steps], [len(candidates(s.model_copy(update={"anchors": []}), paper)) for s in steps]  # fmt: skip
    for r in range(repeat):
        got = parallel(lambda s: sources(s, paper, llm), steps)
        bare = parallel(lambda s: sources(s.model_copy(update={"anchors": []}), paper, llm), steps)  # fmt: skip
        blocks = [[index(paper)[a] for a in g] for g in got]
        said = parallel(lambda k: terms(steps[k], blocks[k], llm), range(len(steps)))
        recall.append(avg([len(m & set(g)) / len(m) for m, g in zip(must, got)]))
        alone.append(avg([len(m & set(g)) / len(m) for m, g in zip(must, bare)]))
        precision.append(
            avg([len(f & set(g)) / max(len(g), 1) for f, g in zip(fine, got)])
        )
        for out, kind in ((picks, "pick"), (followers, "follower")):
            mine = [
                (a, f) for g, f in zip(got, fine) for a, k in g.items() if k == kind
            ]
            out.append(sum(a in f for a, f in mine) / max(len(mine), 1))
        counts = [tokens(bs) for bs in blocks]
        mean.append(avg(counts))
        top.append(max(counts))
        keyed.append(avg([bool(found(t, bs)) for t, bs in zip(said, blocks)]))
        every.append(
            avg([bool(t) and found(t, bs) == t for t, bs in zip(said, blocks)])
        )
        gold = [
            (k, found(t, bs)) for s, t, bs in zip(steps, said, blocks) for k in s.key
        ]
        gold_keys.append(
            avg([any(covers(k, t) for t in ts) for k, ts in gold]) if gold else 1.0
        )
        details.append(f"### Run {r + 1}\n\n" + "\n".join(
            f"- {s.id} {s.name} ({n} tokens, {c} + {cb} judge calls): {', '.join(f'{a} {k} {_mark(a, m, f)}' for a, k in g.items())}"
            f"; missed {sorted(m - set(g)) or 'none'}; alone {sorted(b)}, missed {sorted(m - set(b)) or 'none'}; keys {t} (absent: {[k for k in t if k not in found(t, bs)] or 'none'})"
            for s, g, b, m, f, n, t, bs, c, cb in zip(steps, got, bare, must, fine, counts, said, blocks, *calls)))  # fmt: skip
    return [
        Row("must recall (own anchors removed)", spread(alone), ">= 0.7", avg(alone) >= 0.7, "\n\n".join(details)),
        Row("must recall (own anchors judged)", spread(recall), "info", True),
        Row("precision (must or ok)", spread(precision), ">= 0.7", avg(precision) >= 0.7),
        Row("precision of picks (pooled)", spread(picks), "info", True),
        Row("precision of followers (pooled)", spread(followers), "info", True),
        Row("tokens per step (mean)", spread(mean), "info", True),
        Row("tokens per step (max)", spread(top), f"<= {MAX_LOOKUP_TOKENS}", max(top) <= MAX_LOOKUP_TOKENS),
        Row("steps with >= 1 surviving key", spread(keyed), ">= 0.9", avg(keyed) >= 0.9),
        Row("steps with every key in blocks", spread(every), "info", True),
        Row("gold key recall", spread(gold_keys), "info", True),
    ]  # fmt: skip


def avg(xs: list) -> float:
    return sum(xs) / len(xs)


def _mark(anchor: str, must: set, fine: set) -> str:
    return "must" if anchor in must else "ok" if anchor in fine else "unrelated"

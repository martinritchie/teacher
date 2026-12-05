"""`teacher intrinsic walk`: the data walk (walk.py) against the gold walk. Each gold step is matched to a walk
step by name if one is close, else by one narrow call, then code makes the matching one-to-one in gold order (a walk step taken twice is merged)."""

from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import create_model
from pydantic_ai.models import Model

from teacher.intrinsic import Row, load, sections, spread
from teacher.llm import agent, ask, parallel
from teacher.walk import Step, _plain, keep, steps

NONE = "none"
SAME_NAME = 0.9  # a walk step this close by plain name matches without a call ("inverse short-time Fourier transform" vs "short-time Fourier transform" is 0.88)


def match(gold: dict, walked: list[Step], llm: Model) -> str:
    """The id of the walk step (of the gold step's phase) that does what the gold step does, or "none": the step
    whose plain name is closest, if it is close enough, else one call."""
    close = max(walked, key=lambda s: SequenceMatcher(None, _plain(s.name), _plain(gold["name"])).ratio(), default=None)  # fmt: skip
    if (
        close
        and SequenceMatcher(None, _plain(close.name), _plain(gold["name"])).ratio()
        >= SAME_NAME
    ):
        return close.id
    choice = create_model("Matched", step=(Literal[(*(s.id for s in walked), NONE)], ...))  # type: ignore[valid-type]  # fmt: skip
    return ask(agent("intrinsic/match", choice, thinks=True), llm, choice.model_construct(step=NONE), name=gold["name"], input=gold["input"], does=gold["does"], output=gold["output"], steps=walked).step  # fmt: skip


def one_to_one(picks: list[str]) -> tuple[list[str | None], int]:
    """The picks in gold order with a walk step already taken by an earlier gold step dropped; and how many were."""
    taken, out, merged = set(), [], 0
    for p in picks:
        merged += p in taken
        out.append(None if p == NONE or p in taken else p)
        taken.add(p)
    return out, merged


def order(positions: list[list[int | None]]) -> float:
    """The fraction of consecutive matched gold pairs (within each phase) whose walk positions increase."""
    kept = [[p for p in ps if p is not None] for ps in positions]
    pairs = [(a, b) for ps in kept for a, b in zip(ps, ps[1:])]
    return sum(a < b for a, b in pairs) / len(pairs) if pairs else 1.0


def run(gold: Path, llm: Model, repeat: int) -> list[Row]:
    golds, lookup = load(gold, "walk"), load(gold, "lookup")
    kept = keep(sections(gold), llm)  # tags do not change between runs
    want = [s | {"phase": p} for p in ("inference", "training") for s in golds[p]]

    def one(r: int):
        walked = steps(kept, llm, tagged=True)
        matched, merged = one_to_one(
            parallel(
                lambda g: match(g, [s for s in walked if s.phase == g["phase"]], llm),
                want,
            )
        )
        at = {s.id: k for k, s in enumerate(walked)}
        by = {s.id: s for s in walked}
        hit = dict(zip((g["id"] for g in want), matched))
        recall = [sum(hit[g["id"]] is not None for g in golds[p] if not g.get("optional")) / max(1, sum(not g.get("optional") for g in golds[p])) for p in ("inference", "training")]  # fmt: skip
        spare = {
            p: [s for s in walked if s.phase == p and s.id not in matched]
            for p in ("inference", "training")
        }
        other = {"inference": "training", "training": "inference"}
        wrong = {m for m in parallel(lambda g: match(g, spare[other[g["phase"]]], llm) if spare[other[g["phase"]]] else NONE, want)} - {NONE}  # fmt: skip
        first = next((s.id for s in walked if s.phase == "inference"), None)
        good = [set(by[m].anchors) & {*lookup.get(g["id"], {}).get("must", []), *lookup.get(g["id"], {}).get("ok", [])} for g, m in zip(want, matched) if m]  # fmt: skip
        measure = [*recall, order([[at.get(hit[g["id"]]) for g in golds[p]] for p in ("inference", "training")]),
                         sum(map(bool, good)) / len(good) if good else 0.0, len(wrong), first is not None and first == hit.get(golds["inference"][0]["id"]),
                         len(walked) - len(set(matched) - {None}), merged, len(walked)]  # fmt: skip
        listing = "\n".join(f"{k}. {s.id} {s.name}: {s.does} [{', '.join(s.anchors)}]{' MISPLACED' if s.id in wrong else ''}" for k, s in enumerate(walked, start=1))  # fmt: skip
        table = "\n".join(f"| {g['id']} {g['name']}{' (optional)' if g.get('optional') else ''} | {m and f'{m} {by[m].name}' or '-'} |" for g, m in zip(want, matched))  # fmt: skip
        return (
            measure,
            f"### Run {r + 1}\n\n{listing}\n\n| gold | walk |\n|---|---|\n{table}",
        )

    measures, details = zip(
        *parallel(one, range(repeat))
    )  # runs at once: each walk alone leaves the GPU idle
    cols = list(zip(*measures))
    mean = [sum(c) / len(c) for c in cols]
    names = [("recall (required inference)", ">= 0.9", mean[0] >= 0.9), ("recall (required training)", ">= 0.9", mean[1] >= 0.9),
             ("order (matched gold pairs)", ">= 0.9", mean[2] >= 0.9), ("anchors in gold lookup", ">= 0.8", mean[3] >= 0.8),
             ("misplaced (other phase's gold step)", "<= 0.34", mean[4] <= 0.34), ("inference starts at gold first step", ">= 0.9", mean[5] >= 0.9),
             ("extra walk steps", "info", True), ("merged (walk step for 2+ gold)", "info", True), ("total steps", "info", True)]  # fmt: skip
    return [Row(n, spread(list(c)), t, ok, "\n\n".join(details) if k == 0 else "") for k, ((n, t, ok), c) in enumerate(zip(names, cols))]  # fmt: skip

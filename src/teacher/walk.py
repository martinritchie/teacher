"""The data walk: the steps the data goes through, from the raw input to the final output (inference), then how the
method is trained (training), each anchored in the paper (docs/spine.md). One narrow call per phase (or one for both,
with SPLIT off), then checks in code: unknown anchors dropped, an unanchored step asked about once, duplicates dropped,
ids assigned."""

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field, create_model
from pydantic_ai.models import Model

from teacher.llm import agent, ask, ask_until, parallel, record
from teacher.paper import Section
from teacher.wiki import Tag, _tagger

MAX_WALK_TOKENS = 8500  # of the paper per walk call, as chars / 3.5: with instructions and thinking, under 16k
TRAINING = re.compile(r"\b(train|loss|objective|data|dataset|augment|sampl|batch|optimi[sz])", re.I)  # fmt: skip
OVERVIEW = re.compile(r"overview|method|approach|architecture|framework", re.I)
MAX_STEPS = 20  # per phase; the old walk hit its cap of 12 every time
SAME_NAME = 0.75  # a training step this close by plain name to an inference step citing a same anchor repeats it
REFINE = True  # split each step into the operations it holds, by one call per step
GAPS = True  # ask of each paragraph no inference step cites whether it holds a missing inference step
LOSS = True  # ask whether the training steps hold the loss, and if not add it from the sections
WEIGHTS = re.compile(
    r"\b(moving average|ema|optimi[sz]\w*|weights?|gradients?)\b", re.I
)  # a weight-update step's name
SPLIT = True  # True: one call per phase; False: one call lists both, split by its `phase` field


class Step(BaseModel):
    id: str
    phase: Literal["inference", "training"]
    name: str
    input: str
    does: str
    output: str
    why: str = ""
    anchors: list[str]
    key: list[str] = []
    details: list[
        str
    ] = []  # filled by lookup.details: the operations a coder needs, in order


class Drafted(BaseModel):  # a step as the walker writes it
    name: str
    input: str
    does: str
    output: str
    why: str = ""
    anchors: list[str] = Field(json_schema_extra={"maxItems": 2})


class Both(Drafted):
    phase: Literal["inference", "training"]


class Gap(BaseModel):
    inference: bool = Field(description="Is it done to the data at inference, not only in training or in the loss?")  # fmt: skip
    separate: bool = Field(description="Is it a separate stage missing from the list, not a detail inside a listed step?")  # fmt: skip


class Answer(BaseModel):
    answer: bool


class Refined(BaseModel):  # one step, or the operations it holds
    steps: list[Drafted] = Field(json_schema_extra={"maxItems": 4})


def keep(sections: list[Section], llm: Model) -> list[Section]:
    """The sections that are not evaluation, by one tag call each (as wiki.build tags them)."""
    tags = parallel(lambda s: ask(_tagger, llm, Tag(kind="method", about=""), number=s.number, title=s.title, text=s.text()), sections)  # fmt: skip
    return [s for s, t in zip(sections, tags) if t.kind != "evaluation"]


def walk(sections: list[Section], llm: Model, phase: str, tagged: bool = False, after: list[Step] = ()) -> list[Step]:  # fmt: skip
    """The steps of one phase ("inference", "training", or "both" for one call that lists both), checked. With
    `tagged`, the sections are already free of evaluation; `after` are the inference steps a training walk follows."""
    sections = sections if tagged else keep(sections, llm)
    known = {b.anchor for s in sections for b in s.blocks}
    item = Both if phase == "both" else Drafted
    walked = create_model("Walk", steps=(list[item], Field(json_schema_extra={"maxItems": MAX_STEPS * (2 if phase == "both" else 1)})))  # type: ignore[valid-type]  # fmt: skip

    def clean(w):
        for s in w.steps:
            s.anchors = [a.strip("[] ") for a in s.anchors if a.strip("[] ") in known]
        return w

    def unanchored(w) -> list[str]:
        return [f"Step '{s.name}' has no anchor from the sections: give the anchor of the paragraph that says it, or drop the step if no paragraph does." for s in w.steps if not s.anchors]  # fmt: skip

    drafted = ask_until(agent(f"walk/{phase}", walked, thinks=True), llm, unanchored, clean=clean, fallback=walked(steps=[]), sources=_sources(sections, phase == "training"), after=[s.name for s in after]).steps  # fmt: skip
    for s in drafted:
        if not s.anchors:
            record(walk_problem=f"Step '{s.name}' kept without an anchor.")
    return _ids(_unique([Step(id="", **({"phase": phase} if phase != "both" else {}), **s.model_dump()) for s in drafted], after))  # fmt: skip


def _unique(walked: list[Step], after: list[Step] = ()) -> list[Step]:
    """Without a step whose plain name repeats an earlier one's, nor a training step whose plain name is close to an
    inference step's (in `after` or earlier in `walked`) that cites a same anchor."""
    out, inference = [], list(after)
    for step in walked:
        name = _plain(step.name)
        same = next((o for o in out if _plain(o.name) == name), None) or (step.phase == "training" and next((i for i in inference if set(i.anchors) & set(step.anchors) and SequenceMatcher(None, name, _plain(i.name)).ratio() >= SAME_NAME), None))  # fmt: skip
        if same:
            record(
                walk_problem=f"Step '{step.name}' dropped: it repeats '{same.name}'."
            )
            continue
        inference += [step] if step.phase == "inference" else []
        out.append(step)
    return out


def _plain(name: str) -> str:
    return " ".join(re.sub(r"[_-]", " ", name.lower()).split())


def _sources(sections: list[Section], training: bool = False) -> str:
    """The sections' blocks with anchors, shown in paper order, whole blocks up to MAX_WALK_TOKENS: taken in paper
    order, or for training the overview first, then the sections with the most training, loss and data words."""
    overview = next((s for s in sections if OVERVIEW.search(s.title)), None)
    ranked = sorted(sections, key=lambda s: (s is not overview, -len(TRAINING.findall(s.text())))) if training else sections  # fmt: skip
    left, taken = MAX_WALK_TOKENS * 3.5, set()
    for b in (b for s in ranked for b in s.blocks):
        if (left := left - len(b.text) - len(b.anchor) - 5) < 0:
            break
        taken.add(b.anchor)
    shown = [(s, [b for b in s.blocks if b.anchor in taken]) for s in sections]
    return "\n\n".join(f"## {s.number} {s.title}\n\n" + "\n\n".join(f"[{b.anchor}] {b.text}" for b in bs) for s, bs in shown if bs)  # fmt: skip


def _real(drafted: list[Drafted], known: set[str], phase: str, fallback: list[str]) -> list[Step]:  # fmt: skip
    """Drafted steps as Steps of `phase`, with anchors not in the paper dropped (`fallback` if none is left)."""
    return [Step(id="", phase=phase, **s.model_dump(exclude={"anchors"}), anchors=[a.strip("[] ") for a in s.anchors if a.strip("[] ") in known] or fallback) for s in drafted]  # fmt: skip


def gaps(inference: list[Step], sections: list[Section], llm: Model) -> list[Step]:
    """The inference steps with what the paper says is done to the data at inference but no step has: one yes/no
    call per paragraph no step cites, and for each yes one call that writes the step and says where it goes."""
    if not inference:
        return inference
    inference, cited = _ids(inference), {a for s in inference for a in s.anchors}
    known = {b.anchor for s in sections for b in s.blocks}
    every = [b for s in sections for b in s.blocks]
    before = {
        b.anchor: a for a, b in zip([None, *every], every)
    }  # the block before each: a paragraph may continue it
    blocks = [b for b in every if b.kind in ("text", "code") and b.anchor not in cited]
    missing = [b for b, g in zip(blocks, parallel(lambda b: ask(agent("walk/gap", Gap, thinks=True), llm, Gap(inference=False, separate=False), steps=inference, block=b, before=before[b.anchor]), blocks)) if g.inference and g.separate]  # fmt: skip
    wheres = ["before i1", *(f"after {s.id}" for s in inference)]
    item = create_model("Placed", __base__=Drafted, where=(Literal[tuple(wheres)], ...))  # type: ignore[valid-type]  # fmt: skip
    placed = create_model("Places", steps=(list[item], Field(json_schema_extra={"maxItems": 2})))  # type: ignore[valid-type]  # fmt: skip
    found = parallel(lambda b: ask(agent("walk/place", placed, thinks=True), llm, placed(steps=[]), steps=inference, block=b, before=before[b.anchor]).steps, missing)  # fmt: skip
    slots, source = {w: [] for w in wheres}, {}
    for b, fs in zip(missing, found):
        for f in fs:
            new = _real(
                [Drafted(**f.model_dump(exclude={"where"}))],
                known,
                "inference",
                [b.anchor],
            )
            slots[f.where] += new
            source |= {id(n): (before[b.anchor], b) for n in new}
    added = [x for xs in slots.values() for x in xs]
    raw = dict(zip(map(id, added), parallel(lambda s: ask(agent("walk/first", Answer, thinks=True), llm, Answer(answer=False), step=s, raw=inference[0].input, before=source[id(s)][0], block=source[id(s)][1]).answer, added)))  # fmt: skip
    first = [
        s for s in added if raw[id(s)]
    ]  # acts on the raw input: goes first, wherever it was placed
    record(**({"gap_not_first": [s.name for s in slots["before i1"] if not raw[id(s)]]} if any(not raw[id(s)] for s in slots["before i1"]) else {}))  # fmt: skip
    return _unique(first + [x for s in inference for x in [s, *(a for a in slots[f"after {s.id}"] if not raw[id(a)])]])  # fmt: skip


def loss(training: list[Step], sections: list[Section], llm: Model) -> list[Step]:
    """The training steps, with the loss (1-2 steps, from the sections) put before the first weight-update step if
    a yes/no call finds none of them computes it."""
    if ask(
        agent("walk/has_loss", Answer), llm, Answer(answer=True), steps=training
    ).answer:
        return training
    found = ask(agent("walk/loss", Refined, thinks=True), llm, Refined(steps=[]), sources=_sources(sections, training=True)).steps  # fmt: skip
    k = next(
        (k for k, s in enumerate(training) if WEIGHTS.search(s.name)), len(training)
    )
    return training[:k] + _real(found[:2], {b.anchor for s in sections for b in s.blocks}, "training", []) + training[k:]  # fmt: skip


def refine(walked: list[Step], sections: list[Section], llm: Model) -> list[Step]:
    """Each step split into the operations a listener must build separately (1-4, by one call each), from its
    anchored blocks and the block after them; a step whose reply is empty or invalid is kept as it is."""
    blocks = [b for s in sections for b in s.blocks]
    at = {b.anchor: k for k, b in enumerate(blocks)}

    def one(step: Step) -> list[Step]:
        ks = sorted({at[a] for a in step.anchors if a in at})
        shown = [blocks[k] for k in sorted({*ks, *(k + 1 for k in ks[-1:] if k + 1 < len(blocks))})]  # fmt: skip
        parts = ask(agent("walk/refine", Refined, thinks=True), llm, Refined(steps=[]), step=step, blocks=shown).steps  # fmt: skip
        return _real(parts, set(at), step.phase, step.anchors) or [step]

    return _unique([s for parts in parallel(one, walked) for s in parts])


def steps(sections: list[Section], llm: Model, tagged: bool = False) -> list[Step]:
    """Both phases, inference first, with ids i1.., t1..: walked, paragraphs no inference step cites checked for missing steps (GAPS), and each
    step split where it holds several operations (REFINE)."""
    sections = sections if tagged else keep(sections, llm)
    if SPLIT:
        inference = walk(sections, llm, "inference", tagged=True)
        walked, inference = (
            {id(s) for s in inference},
            gaps(inference, sections, llm) if GAPS else inference,
        )
        training = walk(sections, llm, "training", tagged=True, after=inference)
        inference = untrained(inference, walked, training)
    else:
        walked = walk(sections, llm, "both", tagged=True)
        inference = [s for s in walked if s.phase == "inference"]
        inference, training = gaps(inference, sections, llm) if GAPS else inference, [s for s in walked if s.phase == "training"]  # fmt: skip
    walked = inference + (loss(training, sections, llm) if LOSS else training)
    return _ids(refine(walked, sections, llm) if REFINE else walked)


def untrained(
    inference: list[Step], walked: set[int], training: list[Step]
) -> list[Step]:
    """The inference steps without those the gap check added (not in `walked`) from a paragraph a training step
    cites: what is done only to compute the loss is not on the inference path. Each one dropped is in the trace."""
    cited = {a for s in training for a in s.anchors}
    dropped = [s for s in inference if id(s) not in walked and set(s.anchors) & cited]
    record(**({"gap_dropped": [s.name for s in dropped]} if dropped else {}))
    return [s for s in inference if s not in dropped]


def _ids(walked: list[Step]) -> list[Step]:
    """Inference first, then training, numbered i1.., t1.. in order."""
    ordered = [s for p in ("inference", "training") for s in walked if s.phase == p]
    for p in ("inference", "training"):
        for k, s in enumerate((s for s in ordered if s.phase == p), start=1):
            s.id = f"{p[0]}{k}"
    return ordered

"""The coverage check: is each part of a walk step (input, transform, output, each key term) in its segment?

One narrow yes/no call per item, in parallel. A yes whose quote is not in the text counts as missing. Code alone
checks the script's structure: a segment per step, real anchors, and quotes that are in the paper.
"""

import os
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from teacher.judge import _quoted
from teacher.llm import agent, ask, parallel

if TYPE_CHECKING:
    from teacher.walk import Step


class Found(BaseModel):
    present: bool
    quote: str = Field(description="The segment's words that convey the item, copied exactly; empty if absent.")  # fmt: skip


KEY = "The key term: "
THINKS = os.environ.get("TEACHER_COVERAGE_THINKS", "0") == "1"  # off: 11x faster, as accurate (docs/spine.md)  # fmt: skip
_checker = agent("coverage/covered", Found, thinks=THINKS)


def items(step: "Step") -> list[tuple[str, str]]:
    """(what the model is asked about, the problem if it is missing) for each item of the step."""
    return [(f"What goes into the step: {step.input}", f"The segment does not say what goes in: {step.input}"),
            (f"What the step does: {step.does}", f"The segment does not say what the step does: {step.does}"),
            (f"What comes out of the step: {step.output}", f"The segment does not say what comes out: {step.output}"),
            *((f"{KEY}{k}", f"The segment does not mention the key term: {k}") for k in step.key)]  # fmt: skip


def present(item: str, text: str, llm, votes: int = 1) -> tuple[bool, str]:
    """(whether the item is in the text, a quote); a yes with a quote not in the text is a no. With `votes`,
    the majority of that many calls decides."""
    found = [(f.present and _quoted(f.quote, text) and _enough(f.quote, item), f.quote) for f in [ask(_checker, llm, Found(present=False, quote=""), segment=text, item=item) for _ in range(votes)]]  # fmt: skip
    yes = [f for f in found if f[0]]
    return (True, yes[0][1]) if 2 * len(yes) > votes else (False, found[0][1])


def _enough(quote: str, item: str) -> bool:
    """A yes quote has three words or more, or, for a key term of one or two words, holds a word of the term
    (case and plural aside)."""
    stems = lambda s: {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower())}  # noqa: E731
    term = item.removeprefix(KEY) if item.startswith(KEY) else ""
    return len(quote.split()) >= 3 or (
        0 < len(term.split()) <= 2 and bool(stems(term) & stems(quote))
    )


def check(step: "Step", text: str, llm, votes: int = 3) -> list[tuple[str, bool, str]]:
    """(problem, present, quote) for every item of the step, each decided by a majority of `votes` calls."""
    found = parallel(lambda i: present(i[0], text, llm, votes), items(step))
    return [(problem, ok, quote) for (_, problem), (ok, quote) in zip(items(step), found)]  # fmt: skip


def missing(step: "Step", text: str, llm, votes: int = 3) -> list[str]:
    """The items (input, transform, output, each key) not in text, as problems for a rewriter."""
    return [problem for problem, ok, _ in check(step, text, llm, votes) if not ok]


def structure_problems(steps, segments, blocks_by_step: dict, source_text: str) -> list[str]:  # fmt: skip
    """Code-only checks: every step has a segment, every segment a known step, every cited anchor ([p1.b2]) is
    real, and every quoted span of six or more words is in the source."""
    ids, written = [s.id for s in steps], {s.step for s in segments}
    anchors = {b.anchor for blocks in blocks_by_step.values() for b in blocks}
    return [f"Step {i} has no segment." for i in ids if i not in written] + [
        f"A segment is for an unknown step: {s.step}" for s in segments if s.step not in ids] + [
        f"Segment {s.step} cites an anchor that is not in the paper: {a}" for s in segments for a in re.findall(r"\[(p\d+\.b\d+)\]", s.text) if a not in anchors] + [
        f"Segment {s.step} quotes words that are not in the paper: \"{q}\"" for s in segments for q in re.findall(r"[\"“]([^\"“”]+)[\"”]", s.text) if len(q.split()) >= 6 and not _quoted(q, source_text)]  # fmt: skip

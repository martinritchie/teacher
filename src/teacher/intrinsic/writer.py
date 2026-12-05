"""The step writer alone, from gold inputs (evals/gold/<paper>/writer.json): each case written `repeat` times, then
checked in code where countable and by narrow yes/no judge calls otherwise."""

from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel

from teacher.coverage import grounded, items, present
from teacher.intrinsic import Row, load, spread
from teacher.judge import _quoted
from teacher.llm import agent, ask, parallel
from teacher.lookup import details as find_details
from teacher.paper import Block
from teacher.tts import unspoken
from teacher.spine import MAX_SEGMENT_NUMBERS, SPOKEN_NUMBER, Note, listed, numbers, sentences, write_step  # fmt: skip

CODE, JUDGE = 1.0, 0.8  # targets


class Answer(BaseModel):
    answer: bool
    quote: str


_yesno = agent("intrinsic/yesno", Answer, thinks=True)


def yes(question: str, text: str, llm) -> tuple[bool, str]:
    """A yes/no judge call; a "yes" whose quote is not in the text is overruled."""
    a = ask(_yesno, llm, Answer(answer=False, quote=""), question=question, text=text)
    return a.answer and _quoted(a.quote, text), a.quote


def _step(d: dict):
    try:
        from teacher.walk import Step

        return Step(
            **{"phase": "inference" if d["id"].startswith("i") else "training"} | d
        )
    except ImportError:  # walk.py not written yet
        return SimpleNamespace(**d)


DEPTH = 0.75  # share of the step's gold details (details.json) a segment must say


def checks(
    case: dict, llm, details: list[str] = ()
) -> tuple[str, dict[str, tuple[bool, str]]]:
    step, blocks = _step(case["step"]), [Block(b["anchor"], "text", b["text"]) for b in case["blocks"]]  # fmt: skip
    before, gold = Note(**case["note_in"]), Note(**case["note_out"])
    if hasattr(step, "details"):  # as the pipeline does, before writing
        step.details = find_details(step, blocks, llm)
    seg = write_step(step, blocks, before, llm)
    text, note, source = seg.text, seg.note, "\n\n".join(b.text for b in blocks)
    first = SPOKEN_NUMBER.search(text)
    prefix = " ".join(
        sentences(text[: first.start()] if first else text)[:2]
    )  # before the first number, at most two sentences
    ask_ = lambda q, t=text: yes(q, t, llm)  # noqa: E731
    found = {
        **{f"{k} said (coverage)": present(item, text, llm, votes=3) for k, (item, _) in zip(["input", "transform", "output"], items(step))},
        "no symbols (code)": (not unspoken(text), " ".join(unspoken(text))),
        "no number in first sentence (code)": (not numbers(sentences(text)[0]), first.group() if first else ""),
        "why before first number (judge)": (present(f"Why the step is needed: {step.why}", prefix, llm, votes=3) if step.why else ask_("Does this open by saying why the step is needed: the problem it solves, or what a later step needs from it?", prefix)) if prefix.strip() else (False, ""),
        f"at most {MAX_SEGMENT_NUMBERS} numbers (code)": (len(numbers(text)) <= MAX_SEGMENT_NUMBERS, ", ".join(numbers(text))),
        "no size lists (code)": (not listed(text), " ".join(listed(text))),
        "no size lists (judge)": (lambda a: (not a[0], a[1]))(ask_("Does the text read out a list of sizes, dimensions or hyperparameters?")),
        "built grew by one (code)": (len(note.built) == len(before.built) + 1 and note.built[:-1] == before.built, note.built[-1]),
        "new fact true (judge)": ask_(f"Does the text support this summary of the step, in any wording (a summary may leave details out): {note.built[-1]}", source),
        "reason grounded (judge)": (grounded(text, source, llm), " ".join(sentences(text)[:2])),
        f"details said >= {DEPTH} (coverage)": (lambda d: (sum(d) >= DEPTH * len(d), f"{sum(d)}/{len(d)}"))(parallel(lambda i: present(f"A detail of how the step works: {i}", text, llm, votes=3)[0], details)) if details else (True, "no gold details"),
        "data matches gold (coverage)": present(f"What the data is now: {gold.data}", note.data, llm, votes=3),
    }  # fmt: skip
    return (
        f"### {step.id} {step.name}\n\nDetails found: {getattr(step, 'details', [])}\n\n{text}\n\nData: {note.data}\n\nBuilt: {note.built}",
        found,
    )


def run(gold: Path, llm, repeat: int) -> list[Row]:
    cases, details = load(gold, "writer"), load(gold, "details", {})
    done = parallel(lambda job: checks(cases[job[1]], llm, details.get(cases[job[1]]["step"]["id"], [])), [(r, c) for r in range(repeat) for c in range(len(cases))])  # fmt: skip
    segments = "\n\n".join(s for s, _ in done)
    rows = []
    for name in done[0][1]:
        rates = [sum(done[r * len(cases) + c][1][name][0] for c in range(len(cases))) / len(cases) for r in range(repeat)]  # fmt: skip
        target = CODE if "(code)" in name else JUDGE  # judge: yes/no or coverage
        lines = "\n".join(f"- run {k // len(cases) + 1}, {cases[k % len(cases)]['step']['id']}: {'PASS' if f[name][0] else 'FAIL'} {f[name][1]!r}" for k, (_, f) in enumerate(done))  # fmt: skip
        rows.append(Row(name, spread(rates), f">= {target}", sum(rates) / len(rates) >= target, lines))  # fmt: skip
    rows[0].details = f"{segments}\n\n{rows[0].details}"
    return rows

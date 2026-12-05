"""The step writer: one spoken segment per walk step, threading a running note of what the listener has built.

One writing call per step sees only the step, its blocks and the note. Code checks what it can count (symbols,
numbers, read-out size lists, the first sentence, length, the fact's length) and re-asks with the problems. The
last try is not checked, so code makes the final text speakable and caps its numbers whatever the model wrote.
"""

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from teacher.llm import agent, ask_until, record
from teacher.paper import Block
from teacher.part import ANALOGY, FILLER, SYMBOLIC
from teacher.tts import NUMBER, spell_numbers, unspoken

if TYPE_CHECKING:
    from teacher.walk import Step

MIN_WORDS, MAX_WORDS = 90, 220  # a segment's word budget
MAX_SEGMENT_NUMBERS = 2
MAX_FACT_WORDS = 15
SPOKEN_NUMBER = re.compile(
    rf"\d+(?:\.\d+)?|{NUMBER.pattern}", re.I
)  # digits, or a number in words
SIZE_CHAIN = re.compile(rf"(?:{SPOKEN_NUMBER.pattern})\s+(?:by|times)\s+(?:{SPOKEN_NUMBER.pattern})", re.I)  # fmt: skip
# Invented analogies are cut, but a worked example ("imagine four frames of audio") is kept.
NOT_EXAMPLE = re.compile(ANALOGY.pattern.replace("imagine|", ""), re.I)
LETTER = r"(?<![\w'’-])(?!(?:I|A)(?![\w'’-]))[^\W\da-z_][\u0300-\u036f]?(?![\w'’-])"  # a lone symbol: "X", "Ŷ", "C channels"
DEFINED = re.compile(
    rf"{LETTER}\s+(?:is|are|denotes|stands|represents|means)\b"
)  # "where T is the number of frames"
UNITS = {"ms": "milliseconds", "kHz": "kilohertz", "Hz": "hertz", "dB": "decibels"}
NOTE_LEAK = re.compile(
    r"\s*\b(?:The data now|Built so far|Fact:).*$", re.S
)  # the note copied into the text
VAGUE_START = re.compile(r"^\s*(?:This|That)\b|\bsolves this\b", re.I)
FRAGMENT = re.compile(
    r"^(?:with|where|and|or|of|for|in|which|while|so|but|as|by|to)\b", re.I
)  # what is left of a cut sentence
CLAUSE_END = re.compile(r"[,;:]| (?:with|and|by|using|then|so|which|where|while) ")


class Note(BaseModel):
    data: str  # one sentence: what the data looks like now
    built: list[str]  # one fact (<= 15 words) per earlier step, in order


class Segment(BaseModel):
    step: str  # Step.id
    text: str  # spoken script for this step
    note: Note  # the note after this step (built grows by exactly one fact)


class Written(BaseModel):
    text: str = Field(description="The spoken segment.")
    data: str = Field(description="One sentence: what the data looks like after this step.")  # fmt: skip
    fact: str = Field(description="At most fifteen words: what this step does.")


_writer = agent("step/write", Written)


def write_step(step: "Step", blocks: list[Block], note: Note, llm, problems: list[str] = (), draft: Segment | None = None) -> Segment:  # fmt: skip
    """The segment for `step`, after `note`. With a `draft` and its `problems`, the first try rewrites the draft."""
    old = draft and Written(
        text=draft.text, data=draft.note.data, fact=draft.note.built[-1]
    )
    out = ask_until(_writer, llm, lambda w: check(w, note.data), tries=3, fallback=Written(text=f"{step.does} It gives {step.output}.", data=step.output, fact=step.does), draft=old, problems=list(problems) if draft else [], clean=lambda w: w.model_copy(update={"text": tidy(w.text)}),
                    step=step, blocks=blocks, note=note, min_words=MIN_WORDS, max_words=MAX_WORDS)  # fmt: skip
    return Segment(step=step.id, text=capped(clean(out.text)), note=Note(data=_data(out.data, note.data, step), built=[*note.built, short(out.fact)]))  # fmt: skip


def _data(data: str, before: str, step: "Step") -> str:
    """The note's new `data`, in spoken words; the step's own output when the writer kept the old data or only
    symbols are left."""
    stale = (
        not data.strip()
        or unspoken(data)
        or data.strip().lower() == before.strip().lower()
    )
    plain = (
        re.sub(r"\s+", " ", re.sub(LETTER + r"|[×*^_=]", "", step.output))
        .replace("( ", "(")
        .strip()
    )
    return clean(step.output) or spell_numbers(plain) if stale else spell_numbers(data)


def tidy(text: str) -> str:
    """What code fixes on every try: the note copied into the text, and sentences with an invented analogy or a filler
    claim, are cut; units and numbers are spelled."""
    text = NOTE_LEAK.sub("", text)
    text = " ".join(s for s in sentences(text) if not NOT_EXAMPLE.search(s) and not FILLER.search(s))  # fmt: skip
    return spell_numbers(re.sub(rf"\b({'|'.join(UNITS)})\b", lambda m: UNITS[m.group()], text))  # fmt: skip


def clean(text: str) -> str:
    """The final text, whatever the model wrote: tidied, every clause with a symbol (a shape, a lone letter such as
    "X") cut, and sentences left as fragments dropped. `tts.unspoken` finds nothing in what is left."""
    text = " ".join(filter(None, map(_spoken, sentences(SYMBOLIC.sub("", tidy(text))))))
    return " ".join(
        s for s in sentences(text) if not unspoken(s) and len(s.split()) >= 4
    )


def _spoken(sentence: str) -> str:
    """The sentence without its clauses that hold a symbol, and without lone symbol letters; "" if none is left."""
    parts = re.split(r"(?<=[,;])\s+", sentence)
    clauses = [c for c in parts if not unspoken(c) and not DEFINED.search(c)]
    if clauses != parts and clauses and FRAGMENT.search(clauses[0]):
        return ""
    kept = re.sub(
        r"\s+([,.;!?])", r"\1", re.sub(rf"\s*{LETTER}", "", " ".join(clauses))
    ).strip(" ,;")
    return (
        kept[:1].upper() + kept[1:] + ("" if kept[-1:] in ".!?" else ".")
        if kept
        else ""
    )


def capped(text: str) -> str:
    """The text without the sentences that hold its third and later numbers; each one dropped is in the trace."""
    kept, n = [], 0
    for s in sentences(text):
        n += len(numbers(s))
        ok = n <= MAX_SEGMENT_NUMBERS or not numbers(s)
        kept += [s] if ok else []
        record(**({} if ok else {"capped": s}))  # fmt: skip
    return " ".join(kept)


def short(fact: str) -> str:
    """The fact, cut at the last clause boundary within its first fifteen words if it is longer."""
    if len(fact.split()) <= MAX_FACT_WORDS:
        return fact.strip()
    cut = " ".join(fact.split()[:MAX_FACT_WORDS])
    ends = [m.start() for m in CLAUSE_END.finditer(cut) if m.start() > 0]
    return (cut[: ends[-1]] if ends else cut).rstrip(" ,;:") + "."


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text.strip())


def numbers(text: str) -> list[str]:
    return [m.group().strip() for m in SPOKEN_NUMBER.finditer(text)]


def listed(text: str) -> list[str]:
    """Sentences that read out sizes: three or more numbers, or sizes chained with "by" or "times"."""
    return [s for s in sentences(text) if len(numbers(s)) >= 3 or SIZE_CHAIN.search(s)]


def check(w: Written, data: str = "") -> list[str]:
    """What code finds wrong with a draft: symbols, numbers, size lists, the first sentence, length, data, fact."""
    found, n, words = numbers(w.text), len(w.text.split()), len(w.fact.split())
    symbols = list(dict.fromkeys(m.group() for m in re.finditer(rf"\S*{LETTER}\S*", w.text))) + [u for u in unspoken(w.text) if "shapes" not in u]  # fmt: skip
    return ([f"Say these in words, with no symbols or letters, e.g. 'one vector per token per layer': {', '.join(symbols)}"] if symbols else []) + (
        [f"Write `data` in spoken words, with no symbols or letters: {w.data}"] if unspoken(w.data) or re.search(LETTER, w.data) else []) + (
        ["`data` must say what the data looks like after this step, not before it."] if w.data.strip().lower() == data.strip().lower() else []) + (
        [f"Say at most {MAX_SEGMENT_NUMBERS} numbers. Rephrase the rest without numbers and keep each operation, e.g. 'each image patch gets a small random crop; sometimes a token is masked out': {', '.join(found)}"] if len(found) > MAX_SEGMENT_NUMBERS else []) + (
        [f"Do not read out sizes; say the exact sizes are in the paper: {' '.join(listed(w.text))[:300]}"] if listed(w.text) else []) + (
        ["Start with the problem this step solves, with no number in the first sentence."] if numbers(sentences(w.text)[0]) else []) + (
        ["Make the first sentence state the problem itself, not start with 'This' or 'That' or say 'solves this'."] if VAGUE_START.search(sentences(w.text)[0]) else []) + (
        [f"Write {MIN_WORDS} to {MAX_WORDS} words; this has {n}."] if not MIN_WORDS <= n <= MAX_WORDS else []) + (
        [f"Make the fact at most {MAX_FACT_WORDS} words; it has {words}."] if words > MAX_FACT_WORDS else [])  # fmt: skip

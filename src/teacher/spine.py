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

MIN_WORDS, MAX_WORDS = (
    110,
    200,
)  # a segment's word budget with no details; each detail adds WORDS_PER_DETAIL
WORDS_PER_DETAIL, MOST_WORDS = 35, 380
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
POINTER = re.compile(r"\b(?:exact|precise|specific) (?:sizes|values|settings|numbers|dimensions)\b|\bimplementation details\b", re.I)  # fmt: skip
STOCK = re.compile(r"^(?:This|That|These|It)(?: step| process| approach)? (?:ensures|helps|allows|enables|makes sure|is important|is key)\b", re.I)  # fmt: skip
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
    low, high = budget(step)
    out = ask_until(_writer, llm, lambda w: check(w, note.data, low, high), tries=3, fallback=Written(text=f"{step.does} It gives {step.output}.", data=step.output, fact=step.does), draft=old, problems=list(problems) if draft else [], clean=lambda w: w.model_copy(update={"text": tidy(w.text)}),
                    step=step, blocks=blocks, note=note, min_words=low, max_words=high)  # fmt: skip
    return Segment(step=step.id, text=pointed(capped(clean(out.text)), blocks), note=Note(data=_data(out.data, note.data, step), built=[*note.built, short(out.fact)]))  # fmt: skip


def budget(step: "Step") -> tuple[int, int]:
    """The segment's word range: more words for a step with more operations to say."""
    return MIN_WORDS, min(
        MOST_WORDS, MAX_WORDS + WORDS_PER_DETAIL * len(getattr(step, "details", []))
    )


def pointed(text: str, blocks: list[Block]) -> str:
    """The text with "the exact sizes are in the paper" said at most once, and only if the blocks hold sizes (three
    or more numbers); each sentence cut is in the trace."""
    sizes, kept = (
        len(re.findall(r"\d+(?:\.\d+)?", " ".join(b.text for b in blocks))) >= 3,
        [],
    )
    for s in sentences(text):
        ok = not POINTER.search(s) or (
            sizes and not any(POINTER.search(k) for k in kept)
        )
        kept += [s] if ok else []
        record(**({} if ok else {"pointer_cut": s}))  # fmt: skip
    return " ".join(kept)


def _data(data: str, before: str, step: "Step") -> str:
    """The note's new `data`, in spoken words: the writer's, else the step's output, each cut before its first
    symbol and any dangling words ("of shape"); the step's name if neither leaves three words."""
    fresh = data if data.strip().lower() != before.strip().lower() else ""
    cut = [_unsymbolled(t) for t in (fresh, step.output)]
    return spell_numbers(
        next((c for c in cut if len(c.split()) >= 2), f"the output of {step.name}")
    )


DANGLING = re.compile(r"(?:\s+(?:of shape|with shape|of size|shaped|of|with|each|whose|where|and|by|to|in|as|a|an|the|is|are))+$|[\s,;:(]+$", re.I)  # fmt: skip


def _unsymbolled(text: str) -> str:
    """The text with its symbols (lone letters, shapes, math, digits) taken out and the words around them kept;
    empty brackets and dangling words ("of shape") dropped, and any clause after the first that held a symbol."""
    symbol = rf"\$[^$]*\$|\S*[×*^_=\\]\S*|{LETTER}|\d+(?:\.\d+)?"
    clauses = re.split(r",\s*(?![^()]*\))", text)
    text = ", ".join(clauses[:1] + [c for c in clauses[1:] if not re.search(symbol, c)])
    text = re.sub(rf"\$[^$]*\$|\S*[×*^_=\\]\S*|{LETTER}|\d+(?:\.\d+)?", " ", text)
    text = re.sub(
        r"\(\s*[,;]?\s*\)|\s+(?=[,;:)])|(?<=\()\s+", "", re.sub(r"\s+", " ", text)
    )
    text = re.sub(r"\b(?:of shape|with shape|of size)\s*(?=[,;(]|$)", "", text).strip()
    while (shorter := DANGLING.sub("", text)) != text:
        text = shorter.strip()
    return text.rstrip(".").strip()


def tidy(text: str) -> str:
    """What code fixes on every try: the note copied into the text, sentences with an invented analogy or a filler
    claim, and repeated sentences are cut; units and numbers are spelled."""
    text = NOTE_LEAK.sub("", text)
    kept = [
        s for s in sentences(text) if not NOT_EXAMPLE.search(s) and not FILLER.search(s)
    ]
    text = " ".join(dict.fromkeys(kept))  # a sentence said twice is said once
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


def check(
    w: Written, data: str = "", low: int = MIN_WORDS, high: int = MAX_WORDS
) -> list[str]:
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
        [f"Write {low} to {high} words; this has {n}."] if not low <= n <= high else []) + (
        [f"Cut or replace with an operation each sentence that only says what something ensures or helps: {' '.join(s for s in sentences(w.text) if STOCK.search(s))[:300]}"] if any(STOCK.search(s) for s in sentences(w.text)) else []) + (
        [f"Make the fact at most {MAX_FACT_WORDS} words; it has {words}."] if words > MAX_FACT_WORDS else [])  # fmt: skip

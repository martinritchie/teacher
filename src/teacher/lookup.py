"""For each walk step, the anchored blocks that explain it (docs/spine.md): the step's own blocks judged about it, plus each nearby
block that one yes/no call per block finds the step's writer needs, each followed by the blocks that finish its
sentence after a page break; then, in code, paper order and a token cap. `keys` asks for the terms a segment
covering the step must mention."""

import re

from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from teacher.llm import agent, ask, ask_until, parallel
from teacher.paper import Block, Section
from teacher.tts import unspoken

MAX_LOOKUP_TOKENS = 2500  # the blocks handed to the step writer
MAX_DETAILS = 6  # operations per step a segment must say
MAX_FOLLOWERS = 2  # blocks a kept block may pull in after it
FLOATS = {
    "image",
    "table",
    "page_footnote",
}  # set apart from the text: skipped when following a sentence
CAPTIONS = {
    "image",
    "page_footnote",
}  # a figure's caption or a footnote adds nothing by ear: never a candidate
STOP = {"with", "from", "into", "onto", "over", "each", "step", "the", "and", "per", "for", "of", "to", "a", "an", "in", "by"}  # fmt: skip


class About(BaseModel):
    answer: bool = Field(
        description="True only if the paragraph is mainly about this step."
    )


class Terms(BaseModel):
    terms: list[str] = Field(
        max_length=3, description="1-3 terms, or one number, copied from the blocks."
    )


class Detail(BaseModel):
    detail: str = Field(
        description="One operation a coder needs, in plain words, with no symbols."
    )
    quote: str = Field(
        description="The words of the blocks that say it, copied exactly."
    )


class Details(BaseModel):
    details: list[Detail] = Field(max_length=MAX_DETAILS)


_judge = agent("lookup/about", About)
_details = agent("lookup/details", Details, thinks=True)
_keys = agent("lookup/keys", Terms)


def index(sections: list[Section]) -> dict[str, Block]:
    return {b.anchor: b for s in sections for b in s.blocks}


def tokens(blocks: list[Block]) -> int:
    return sum(len(b.text) for b in blocks) // 4


def lookup(step, sections: list[Section], llm: Model) -> list[Block]:
    blocks = index(sections)
    return [blocks[a] for a in sources(step, sections, llm)]


def sources(step, sections: list[Section], llm: Model) -> dict[str, str]:
    """Anchor -> "own", "pick" or "follower", in paper order: the step's own blocks judged about it (the first if
    none is), then each picked block (paper order) with its followers while they fit under MAX_LOOKUP_TOKENS."""
    blocks, follow, shown = (
        index(sections),
        _followers(sections),
        candidates(step, sections),
    )
    own = [a for a in step.anchors if a in blocks]
    judged = parallel(lambda c: ask(_judge, llm, About(answer=False), step=step, title=c[0], block=c[1], before=c[2]).answer, [_context(sections)[a] for a in own] + shown)  # fmt: skip
    own, yes = [a for a, y in zip(own, judged) if y] or own[:1], judged[len(own) :]
    keep = dict.fromkeys(own, "own")
    for a in [*own, *(b.anchor for (_, b, _), y in zip(shown, yes) if y)]:
        group = {a: keep.get(a, "pick")} | {
            f: "follower" for f in follow.get(a, []) if f not in keep
        }
        if tokens([blocks[b] for b in keep | group]) > MAX_LOOKUP_TOKENS:
            break  # this pick and every later one are dropped
        keep |= group
    return {a: keep[a] for a in blocks if a in keep}


def candidates(step, sections: list[Section]) -> list[tuple[str, Block, str]]:
    """(section title, block, the text before it if it is an equation) for each block but the step's own and
    captions, in the sections holding the step's own blocks, the section on each side of those, and any section
    whose title shares a content word with the step's name; every section if that leaves none."""
    words = lambda t: {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2}  # noqa: E731  # fmt: skip
    near = [s for k, s in enumerate(sections) if words(s.title) & words(step.name) or any(b.anchor in step.anchors for t in sections[max(k - 1, 0) : k + 2] for b in t.blocks)]  # fmt: skip
    context = _context(sections)
    return [context[b.anchor] for s in near or sections for b in s.blocks if b.kind not in CAPTIONS and b.anchor not in step.anchors]  # fmt: skip


def _context(sections: list[Section]) -> dict[str, tuple[str, Block, str]]:
    """Anchor -> (section title, block, the text before it if it is an equation), as the judge is shown it."""
    return {b.anchor: (s.title, b, s.blocks[k - 1].text if k and b.kind == "equation" else "") for s in sections for k, b in enumerate(s.blocks)}  # fmt: skip


def _followers(sections: list[Section]) -> dict[str, list[str]]:
    """The blocks that finish a block's sentence, within its section and skipping floats, at most MAX_FOLLOWERS: the
    next block follows only if this one ends without terminal punctuation and the next starts in lower case."""
    follow = {}
    for s in sections:
        flow = [b for b in s.blocks if b.kind not in FLOATS]
        for k, b in enumerate(flow):
            chain, last = [], b
            for n in flow[k + 1 : k + 1 + MAX_FOLLOWERS]:
                if re.search(r"[.!?:]\W*$", last.text) or not n.text[:1].islower():
                    break
                chain.append(n.anchor)
                last = n
            follow[b.anchor] = chain
    return follow


def keys(step, blocks: list[Block], llm: Model) -> list[str]:
    """1-3 terms (or one number) a segment covering the step must mention, only those found in the blocks."""
    return found(terms(step, blocks, llm), blocks)


def details(step, blocks: list[Block], llm: Model) -> list[str]:
    """Up to MAX_DETAILS operations a coder needs to build the step, in order, each backed by a quote from the blocks.
    A detail may hold sizes or symbols: the writer says it in words."""
    text = "\n\n".join(b.text for b in blocks)
    found = ask(_details, llm, Details(details=[]), step=step, blocks=blocks).details
    return [d.detail for d in found if d.detail.strip() and _backed(d.quote, text)]


def _backed(quote: str, text: str) -> bool:
    """Whether every part of the quote (split at "..." or "[...]", anchors dropped) is in the text."""
    from teacher.judge import _quoted

    parts = re.split(r"\s*(?:\[\.\.\.\]|\.\.\.|…)\s*", re.sub(r"\[p\d+\.b\d+\]", "", quote))  # fmt: skip
    return any(p.strip() for p in parts) and all(_quoted(p, text) for p in parts if len(p.split()) >= 2)  # fmt: skip


def terms(step, blocks: list[Block], llm: Model) -> list[str]:
    """The key finder's sayable terms, asked once more if none is in the blocks."""
    problem = ["None of these terms is written in the blocks in words. Copy spans of one to four words exactly as the blocks write them, with no symbols, not the step's name."]  # fmt: skip
    check = lambda t: [] if found(sayable(t.terms), blocks) else problem  # noqa: E731
    return sayable(ask_until(_keys, llm, check, fallback=Terms(terms=[]), step=step, blocks=blocks).terms)  # fmt: skip


def sayable(terms: list[str]) -> list[str]:
    """The terms a writer can say: words and hyphens only, none tts.unspoken flags, each with a word of 3+ letters."""
    return [t for t in terms if re.fullmatch(r"[\w\s'-]+", t) and not unspoken(t) and re.search(r"[A-Za-z]{3}", t)]  # fmt: skip


def found(terms: list[str], blocks: list[Block]) -> list[str]:
    """The terms whose words appear in a row in the blocks' text, ignoring case, punctuation and a plural "s"."""
    text = _words(" ".join(b.text for b in blocks))
    return [t for t in terms if _words(t).strip() and _words(t) in text]


def covers(a: str, b: str) -> bool:
    """Whether either term's words appear in a row in the other's."""
    return bool(_words(a).strip() and _words(b).strip()) and (
        _words(a) in _words(b) or _words(b) in _words(a)
    )


def _words(text: str) -> str:
    """ " time transformer " for "Time-Transformers": lower-case words, a plural "s" dropped, padded for matching."""
    return (
        " "
        + " ".join(
            re.sub(r"(?<=[a-z]{3})s$", "", w)
            for w in re.findall(r"[a-z0-9]+", text.lower())
        )
        + " "
    )

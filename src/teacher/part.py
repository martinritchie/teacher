"""One checked spoken part about one component of a method, shared by `teacher run` and the outline tree.

The writer narrates the component from its brief; a listener, who hears only the narration, writes pseudocode
from it; a checker compares that with the component and its source. Problems, and any word TTS would read
badly, go back to the writer once.
"""

import re
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from teacher.llm import Problems, agent, ask, ask_until
from teacher.tts import MAX_NUMBERS, NUMBER, spell_numbers, unspoken

MAX_PART_WORDS = (
    400  # a chapter is three calls; a longer one pads. --minutes only ever shortens
)
# About 4k tokens of source per part; keeps the checker inside its window.
MAX_SOURCE_CHARS = 16000
# Whether a listener and a checker review each part before a rewrite. With CHECK_PARTS False only symbols that code
# cannot spell (1/n, Greek letters) send a part back. Set by evals: see README, "The part loop".
CHECK_PARTS = False
# Whether the three chapter writers see the part's source text, or only its page (the checker always does).
WRITER_SOURCE = True


class Term(BaseModel):
    name: str = Field(
        description="The plain name used for this thing everywhere in the episode, e.g. 'the noise level'."
    )
    symbol: str | None = Field(
        description="How the paper writes it, as it is spoken, e.g. 'sigma'. Null if the paper uses no symbol."
    )
    meaning: str


class Detail(BaseModel):
    purpose: str = Field(
        description="One sentence: the concept, what this piece does to the data as an idea, and its place in the pipeline."
    )
    why: str = Field(
        default="",
        description="The problem it solves and why it is built this way, as the source argues it: what would go wrong without it, or what the simpler alternative misses. Empty if the source gives no reason.",
    )
    why_quote: str = Field(
        default="",
        description="The sentence of the source that gives that reason, copied exactly. Empty if `why` is.",
    )
    intuition: str = Field(
        default="",
        description="The mental picture that makes the build obvious: one concrete example in the paper's own setting, followed through this component, e.g. 'an eight-second stereo clip becomes a spectrogram; cut its frequencies into strips, and each strip in each frame becomes one vector'. No analogy the source does not make.",
    )
    inputs: str = Field(
        description="What comes in, in words, with its rough shape if it has one, e.g. 'one vector per token' or 'the observed data and a prior'. No symbols."
    )
    standard: list[str] = Field(
        default=[],
        description="The standard building blocks it uses (an MLP, a Transformer layer, attention, a normalisation, an activation, an optimiser), each in a few words with only what this paper changes, e.g. 'a pre-norm Transformer layer with rotary position embeddings'. Their insides are never spelled out anywhere.",
    )
    steps: list[str] = Field(
        json_schema_extra={
            "maxItems": 5
        },  # enforced by the decoder's grammar, not by validation
        description="A naive first implementation, at most five steps, in plain words: what you would write, in order. A standard building block is one step that names it. An equation becomes the operations it performs. Only numbers you cannot implement without. No symbols, subscripts or formulas.",
    )
    outputs: str = Field(
        description="What comes out, and which other component uses it."
    )


class Component(Detail):
    name: str = Field(description="A name from the glossary.")
    inside: str = Field(
        default="",
        description="The component this one is a piece of, by its name; empty if it is not inside another.",
    )
    chunks: list[int] = Field(
        description="Numbers of the sections that describe this component, most important first."
    )
    words: int = Field(
        description="Spoken length in words, by how much explaining it needs: about 120 for a simple piece, up to 300 for the most novel one."
    )


class Brief(BaseModel):
    """Everything the writer and checker see for one part."""

    component: Component
    outline: list[Component]  # every component, so the writer knows what not to cover
    source: str
    words: int
    # What the listener heard before the method: the abstract and the contributions.
    heard: str = ""
    glossary: list[Term] = []
    key_numbers: list[str] = []


class Reconstruction(BaseModel):
    pseudocode: str = Field(
        description="Pseudocode for the last part, written from the narration alone."
    )


_writer = agent("part/writer")
_listener = agent("part/listener", Reconstruction)
_checker = agent("part/checker", Problems, thinks=True)


def component(
    name: str, steps: tuple[str, ...] | list[str] = (), words: int = 0
) -> Component:
    """A component known only by name and steps, such as a leaf of the outline tree."""
    return Component(
        name=name,
        purpose="",
        inputs="",
        steps=list(steps),
        outputs="",
        chunks=[],
        words=words,
    )


def write_part(
    brief: Brief, parts: list[str], llm: Model, log: list | None = None
) -> str:
    """The part for `brief`, continuing from `parts`, the parts the listener has heard so far. With `log`, each
    checked draft is added to it with its problems, split into the checker's and the symbol check's."""
    values: dict[str, Any] = dict(brief) | {"previous": _previous(parts)}

    def check(part: str) -> list[str]:
        if not CHECK_PARTS:
            symbols = spoken_problems(part)
            if log is not None:
                log.append({"draft": part, "checker": [], "symbols": symbols})
            return symbols
        fallback = Reconstruction(pseudocode="UNCLEAR: the listener wrote nothing.")
        heard = "\n\n".join(parts)
        pseudocode = ask(_listener, llm, fallback, heard=heard, part=part).pseudocode
        verdict = ask(
            _checker,
            llm,
            Problems(problems=[]),
            part=part,
            pseudocode=pseudocode,
            **values,
        )
        symbols = unspoken(part)
        if log is not None:
            log.append({"draft": part, "checker": verdict.problems, "symbols": symbols})
        return symbols + verdict.problems

    return ask_until(
        _writer, llm, check, clean=spell_numbers, **values
    ).strip()  # numbers in words without a rewrite


MOVES = {
    "concept": 0.35,
    "intuition": 0.25,
    "implementation": 0.4,
}  # a chapter's calls, in order, and their share of its words
_moves = {m: agent(f"part/{m}") for m in MOVES}


ANALOGY = re.compile(r"\b(imagine|think of|picture (?:it|this|each)|(?:it'?s|is|are|works|acts) (?:just )?like|like (?:an?|weaving|slicing|cutting) |as if|slices? of an?|tapestry|jigsaw|puzzle)", re.I)  # fmt: skip
FILLER = re.compile(r"\b(crucial|at the heart of|plays? an? (?:key|vital|central|crucial|important) role|without (?:it|this),? the model (?:would|might|could) (?:struggle|miss|lose|not)|more reliable|robust and efficient|state[- ]of[- ]the[- ]art)", re.I)  # fmt: skip
SYMBOLIC = re.compile(
    r"\s*\([^()]*[×_^=\\][^()]*\)"
)  # "(C×T×F_n)": a shape or formula in brackets


def explain(brief: Brief, parts: list[str], llm: Model) -> str:
    """A chapter in three narrow calls, each continuing the last: the concept and why, the intuition, then a
    naive implementation. The intuition is skipped for a part with no worked example on its page, or with at
    most one step (such as a standard transform). Each call is checked for symbols, letter shapes, too many
    numbers and sentences the chapter already said; analogies and filler claims are cut in code."""
    done: list[str] = []
    for move, share in MOVES.items():
        if move == "intuition" and (
            not brief.component.intuition or len(brief.component.steps) <= 1
        ):
            continue
        values = dict(brief) | {"source": brief.source if WRITER_SOURCE else "", "previous": _previous([*parts, *done]), "chapter": "\n\n".join(done), "words": max(round(brief.words * share), 20)}  # fmt: skip
        done.append(ask_until(_moves[move], llm, lambda text: _problems(text, done), clean=_clean, **values).strip())  # fmt: skip
    return "\n\n".join(d for d in done if d)


def _clean(text: str) -> str:
    """What code can fix without a rewrite: sentences with an analogy the paper does not make or a filler claim
    are cut, a bracketed symbol expression is said as such, and numbers are spelled out."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = " ".join(
        s for s in sentences if not ANALOGY.search(s) and not FILLER.search(s)
    )
    return spell_numbers(SYMBOLIC.sub(" (a shape the paper gives in symbols)", kept))


def _problems(text: str, earlier: list[str]) -> list[str]:
    return spoken_problems(text) + _repeats(text, earlier)


def _repeats(text: str, earlier: list[str]) -> list[str]:
    """Sentences this part repeats, nearly word for word, from earlier in the chapter."""
    said = {_words(s) for e in earlier for s in re.split(r"(?<=[.!?])\s+", e)}
    again = [
        s
        for s in re.split(r"(?<=[.!?])\s+", text)
        if len(s.split()) > 5 and _words(s) in said
    ]
    return (
        [f"Do not repeat what the chapter already said: {' '.join(again)[:300]}"]
        if again
        else []
    )


def _words(sentence: str) -> str:
    return " ".join(re.findall(r"[a-z]+", sentence.lower()))


def spoken_problems(text: str) -> list[str]:
    """What TTS would read badly, and numbers beyond the few a first implementation needs."""
    numbers = NUMBER.findall(text)
    return unspoken(text) + ([f"Say at most two numbers, those a first implementation needs; leave out the others: {', '.join(numbers)}"] if len(numbers) > MAX_NUMBERS else [])  # fmt: skip


def _previous(parts: list[str]) -> str:
    """The last two sentences the listener heard: enough to continue from, too little to copy."""
    return " ".join(re.split(r"(?<=[.!?])\s+", parts[-1].strip())[-2:]) if parts else ""

"""The script of a `teacher run` episode, in chapters, each told everything the listener has already heard:
1. the paper: its title, then the authors grouped by institution, and anyone the front page thanks;
2. the contributions, for a listener who knows ML but not this subfield;
3. an introduction that ties them together: what the work is about, in the episode's own words (the abstract is
   the authors' text, so it is paraphrased, never read out);
4. how it works: notes on every section, one planner call that outlines the method as components, then for
   each component a detail pass over the full text of its sections and a checked part (see part.py), one
   chapter each.
The script is Markdown: a `## ` heading starts each chapter, and every other block is a spoken paragraph.
"""

import re
from typing import Any

import semchunk
from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from teacher.judge import _quoted
from teacher.paper import Section
from teacher import walk
from teacher.coverage import missing, structure_problems
from teacher.lookup import details, keys, lookup
from teacher.spine import Note, write_step
from teacher import wiki as wikis
from teacher.wiki import Wiki, build
from teacher.llm import agent, ask, ask_until, parallel, record
from teacher.part import (
    MAX_PART_WORDS,
    MAX_SOURCE_CHARS,
    Brief,
    Component,
    Detail,
    Term,
    explain,
    spoken_problems,
)
from teacher.settings import SCRIPT_MODEL, WORDS_PER_MINUTE
from teacher.tts import spell_numbers, unspoken

MAX_SECTION_CHARS = 12000  # about 3k tokens of abstract, introduction or conclusion
COPIED_WORDS = 8  # a run of this many words taken from the abstract is a quotation, not a paraphrase
MAX_NAMED = 10  # authors named per institution; the rest are counted
SPINE = True  # with sections: the method is the data walk, one chapter per step (docs/spine.md); off: the old path
SPOKEN = "Plain spoken English: no symbols, LaTeX or markup; numbers and acronyms as they are said."


class Introduction(BaseModel):
    text: str = Field(
        description=f"What the work is about and why it matters, in your own words, about as long as the abstract. {SPOKEN}"
    )


class Affiliation(BaseModel):
    institution: str = Field(
        description=f"The institution as it would be said aloud, e.g. 'WeChat AI, at Tencent'. {SPOKEN}"
    )
    authors: list[str] = Field(
        description="Full names exactly as printed, in the paper's order."
    )


class Credits(BaseModel):
    title: str = Field(
        description=f"The work's title as printed on the front page, in title case if it is printed in capitals. {SPOKEN}"
    )
    affiliations: list[Affiliation] = Field(
        description="Every institution on the front page, in the order of its first author. An author with several appears under each."
    )
    thanks: str = Field(
        description=f"If the front page explicitly thanks people or organisations, one or two sentences saying whom and for what. Empty if it thanks no one. {SPOKEN}"
    )


class Contribution(BaseModel):
    problem: str = Field(
        description=f"The problem this contribution addresses, in one or two sentences. {SPOKEN}"
    )
    before: str = Field(
        description=f"What people did before, and where it fell short. {SPOKEN}"
    )
    new: str = Field(
        description=f"What the authors do differently, and why that helps. {SPOKEN}"
    )


class Contributions(BaseModel):
    context: str = Field(
        description=f"The background the abstract takes for granted, for someone who knows ML broadly but not this area. Do not restate the abstract. {SPOKEN}"
    )
    items: list[Contribution] = Field(
        description="One to four contributions, in the order the paper gives them."
    )

    def spoken(self) -> list[str]:
        return [self.context, *(f"{i.problem} {i.before} {i.new}" for i in self.items)]


class Method(BaseModel):
    glossary: list[Term] = Field(
        description="Every quantity, module or procedure the method names. All later parts use these names only."
    )
    components: list[Component] = Field(
        min_length=1,
        description="Two to seven, in the order someone implementing the method would build them.",
    )
    key_numbers: list[str] = Field(
        description="Only values a first implementation needs, each written in words with what it controls, e.g. 'four tokens per vector'."
    )


_introducer = agent("episode/introduction", Introduction)
_credits_reader = agent("episode/credits", Credits)
_contributions_writer = agent("episode/contributions", Contributions)
_section_notes = agent("episode/section_notes")
_planner = agent("episode/planner", Method, thinks=True)
_detailer = agent("episode/detailer", Detail, thinks=True)
_big_picture = agent("episode/big_picture")


def split_into_chunks(markdown: str, model: str, max_tokens: int) -> list[str]:
    """The source's sections, each starting with its heading, split further only where one is over
    `max_tokens` (counted with the script model's tokenizer)."""
    sections: list[str] = []
    for s in re.split(r"(?m)^(?=#)", markdown):
        heading_only = sections and "\n" not in sections[-1].strip()
        sections[-1:] = [sections[-1] + s] if heading_only else [*sections[-1:], s]
    tokenizer = (
        SCRIPT_MODEL if model.startswith("claude-") else model
    )  # an API model has no local tokenizer
    split: Any = semchunk.chunkerify(tokenizer, max_tokens)
    return [c for s in sections if s.strip() for c in split(s.strip())]


def write_episode(
    markdown: str,
    front: str,
    chunks: list[str],
    llm: Model,
    minutes: int,
    sections: list[Section] | None = None,
) -> str:
    """The script, as Markdown chapters; every call goes to the trace, if one is open (llm.start_trace). With the
    paper's section tree, the method is planned from a wiki of it (wiki.py); otherwise from notes on each chunk.
    Either is made while the opening is written, since it does not depend on what was heard."""

    def opening() -> list[tuple[str, str]]:
        """The paper's name and authors, its contributions, then an introduction that ties them together."""
        paper = _credits(front, llm)
        contributions = ask_until(
            _contributions_writer,
            llm,
            lambda c: unspoken(" ".join(c.spoken())),
            heard=paper,
            introduction=_section(markdown, "introduction") or chunks[0],
            conclusion=_section(markdown, "conclusions?"),
        )
        said = "\n\n".join(contributions.spoken())
        abstract = _section(markdown, "abstract") or chunks[0][:MAX_SECTION_CHARS]
        introduction = _introduce(abstract, f"{paper}\n\n{said}".strip(), llm)
        return [
            ("The paper", paper),
            ("Contributions", said),
            ("Introduction", introduction),
        ]

    def all_notes() -> list[str]:
        return parallel(lambda c: ask(_section_notes, llm, chunk=c), chunks)

    def the_wiki() -> Wiki | None:
        wikis.WIKI_PARTS = (
            not SPINE
        )  # one switch: the old wiki parts only without the spine
        return build(sections, llm) if sections else None

    chapters, notes, wiki = parallel(
        lambda job: job(), [opening, lambda: [] if sections else all_notes(), the_wiki]
    )
    if wiki and SPINE and (spine := _spine(wiki, llm)):
        chapters += spine
        return "\n\n".join(f"## {title}\n\n{text}" for title, text in chapters if text)
    heard = "\n\n".join(text for _, text in chapters)
    if wiki and wiki.parts:
        method, sources = _from_wiki(wiki)
    else:
        notes = notes or all_notes()
        method = ask(
            _planner,
            llm,
            notes=notes,
            headings=[_headings(c) for c in chunks],
            heard=heard,
        )
        method, sources = _detail(method, chunks, llm)
    big_picture, parts = _how_it_works(method, sources, heard, minutes, llm)
    chapters.append(("The big picture", big_picture))
    chapters += [(c.name[:1].upper() + c.name[1:], p) for c, p in zip(method.components, parts)]  # fmt: skip
    return "\n\n".join(f"## {title}\n\n{text}" for title, text in chapters if text)


def _spine(wiki: Wiki, llm: Model) -> list[tuple[str, str]]:
    """The spoken path of the data (code), then one chapter per walk step, written in order from its looked-up
    blocks and the running note; a segment the coverage check finds items missing from is rewritten once."""
    kept = [
        s for s, t in zip(wiki.sections, wiki.tags) if t.kind != "evaluation"
    ]  # tagged once, by wiki.build
    steps = walk.steps(kept, llm, tagged=True)
    if not steps:
        record(spine_problem="The walk found no steps: the old path is used.")
        return []

    def look(step):
        blocks = lookup(step, kept, llm)
        step.key, step.details = keys(step, blocks, llm), details(step, blocks, llm)
        return blocks

    found = parallel(look, steps)
    notes, segments = [Note(data=steps[0].input, built=[])], []
    for step, blocks in zip(steps, found):
        segments.append(write_step(step, blocks, notes[-1], llm))
        notes.append(segments[-1].note)
    ks = range(len(steps))
    told = ["\n\n".join(b.text for b in bs) for bs in found]
    misses = parallel(
        lambda k: missing(steps[k], segments[k].text, llm, source=told[k]), ks
    )
    rewrites = parallel(lambda k: write_step(steps[k], found[k], notes[k], llm, problems=misses[k], draft=segments[k]) if misses[k] else segments[k], ks)  # fmt: skip
    after = parallel(lambda k: missing(steps[k], rewrites[k].text, llm, source=told[k]) if misses[k] else [], ks)  # fmt: skip
    # the version with fewer misses is kept (a tie keeps the rewrite); its note is not passed on, since later steps are already written
    segments = [r if len(a) <= len(m) else g for g, r, m, a in zip(segments, rewrites, misses, after)]  # fmt: skip
    source = "\n\n".join(s.text() for s in wiki.sections)
    record(spine_structure=structure_problems(steps, segments, {s.id: b for s, b in zip(steps, found)}, source),
           coverage_before=dict(zip([s.id for s in steps], misses)), coverage_after=dict(zip([s.id for s in steps], after)),
           coverage_counts={s.id: [len(m), len(a)] for s, m, a in zip(steps, misses, after) if m})  # fmt: skip
    return [("The big picture", _path(steps))] + [(_said(s.name)[:1].upper() + _said(s.name)[1:], g.text) for s, g in zip(steps, segments)]  # fmt: skip


def _path(steps: list[walk.Step]) -> str:
    """The inference steps in order, then the training steps, as a few spoken sentences."""
    names = [_said(s.name) for s in steps if s.phase == "inference"]
    training = [_said(s.name) for s in steps if s.phase == "training"]
    said = [f"First, {names[0]}."] * bool(names) + [f"Then, {n}." for n in names[1:-1]] + [f"Finally, {names[-1]}."] * (len(names) > 1)  # fmt: skip
    return " ".join(["Here is the path the data takes.", *said] + [f"Training comes after that: {_listed(training)}."] * bool(training))  # fmt: skip


def _said(name: str) -> str:
    """A step name as it can be spoken: numbers in words, words with a symbol left out."""
    return " ".join(w for w in spell_numbers(re.sub(r"[_-]", " ", name)).split() if not unspoken(w)) or "the next step"  # fmt: skip


def _introduce(abstract: str, heard: str, llm: Model) -> str:
    """What the work is about, from its abstract but in other words, after the listener has `heard` the paper's
    name, authors and contributions: written again once if it copies a run of the abstract's words or keeps
    symbols."""

    def check(i: Introduction) -> list[str]:
        copied, announced = (
            _copied(abstract, i.text),
            re.match(r"[^.\n]*:\s*\n", i.text),
        )
        return (
            unspoken(i.text)
            + bool(announced)
            * [
                f'Start with the content itself: "{announced and announced.group().strip()}" would be read aloud.'
            ]
            + bool(copied)
            * [
                f'These words are copied from the abstract: "{copied}". Say it in your own words.'
            ]
        )

    return ask_until(_introducer, llm, check, abstract=abstract, heard=heard).text


def _credits(front: str, llm: Model) -> str:
    """The title, then the authors grouped by institution, then whom the front page thanks. Asked again once if it
    names someone, or has a word in the title, that is not on the page."""
    if not front.strip():
        return ""
    page = re.sub(r"\W+", " ", front.lower())

    def check(c: Credits) -> list[str]:
        names = [n for a in c.affiliations for n in a.authors]
        absent = [
            n for n in names if re.sub(r"\W+", " ", n.lower()).strip() not in page
        ]
        unprinted = [
            w
            for w in re.findall(r"[a-z0-9]+", c.title.lower())
            if w not in page.split()
        ]
        return [f"Not on the front page: {', '.join(absent)}. Copy names exactly as printed."] * bool(absent) + [  # fmt: skip
            f"The title has words the front page does not print: {', '.join(unprinted)}. Copy it as printed."] * bool(unprinted)  # fmt: skip

    credits = ask_until(_credits_reader, llm, check, front=front)
    everyone = list(dict.fromkeys(n for a in credits.affiliations for n in a.authors))
    # an author's own name or a web address is not an institution (a blog post often names none)
    places = [a for a in credits.affiliations if a.authors and a.institution.strip() and a.institution not in everyone and not re.search(r"\.\w", a.institution)]  # fmt: skip
    named: set[str] = set()
    lines = [] if places or not everyone else [f"The authors are {_listed(_capped(everyone))}." if len(everyone) > 1 else f"The author is {everyone[0]}."]  # fmt: skip
    for a in places:
        names = _capped(a.authors)
        also = " also" if set(a.authors) <= named else ""
        lines.append(
            f"{_listed(names)} {'are' if len(names) > 1 else 'is'}{also} at {a.institution}."
        )
        named |= set(a.authors)
    thanks = (
        credits.thanks if re.search(r"thank|grateful|acknowledg", front, re.I) else ""
    )
    title = credits.title.strip().rstrip(".")
    return "\n\n".join(filter(None, [title and f"{title}.", " ".join(lines), thanks]))


def _detail(method: Method, chunks: list[str], llm: Model) -> tuple[Method, list[str]]:
    """Each component's mechanism rewritten from its sections, all at once; a reason the source does not give is
    dropped. Also each component's source text."""
    sources = [_source(c.chunks, chunks) for c in method.components]

    def detailed(k: int) -> Component:
        c = method.components[k]
        fallback = Detail(**c.model_dump(include=set(Detail.model_fields)))
        d = ask(_detailer, llm, fallback, glossary=method.glossary, outline=method.components, component=c, source=sources[k])  # fmt: skip
        d = d if _quoted(d.why_quote, sources[k]) else d.model_copy(update={"why": ""})
        return c.model_copy(update=d.model_dump())

    return method.model_copy(
        update={"components": parallel(detailed, range(len(sources)))}
    ), sources


METHOD_WORDS = 1100  # the method chapters' total, about eight minutes; longer is heard but not kept


def _from_wiki(wiki: Wiki) -> tuple[Method, list[str]]:
    """The method as the wiki's parts in reading order (a part, then the parts inside it), each page a component,
    with its sections' text as its source; the glossary is every page's terms, once each. METHOD_WORDS is shared out by each source's length."""
    order = wiki.ordered()
    sources = ["\n\n".join(f"## {s.number} {s.title}\n\n{s.text()}" for s in wiki.homes[k])[:MAX_SOURCE_CHARS] for k in order]  # fmt: skip
    weights = [
        len(src.split()) ** 0.5 for src in sources
    ]  # longer sources get more words, but not in proportion
    words = [
        min(max(round(METHOD_WORDS * w / sum(weights)), 120), MAX_PART_WORDS)
        for w in weights
    ]
    components = [Component(name=wiki.parts[k].name, inside=wiki.parts[k].inside, purpose=p.what, why=p.why, why_quote=p.why_quote, intuition=p.intuition, inputs=p.inputs,
                            outputs=p.outputs, steps=p.steps, chunks=[], words=w)
                  for k, p, w in ((k, wiki.pages[k], w) for k, w in zip(order, words))]  # fmt: skip
    terms = {t.name.lower(): Term(name=t.name, symbol=None, meaning=t.meaning) for k in order for t in wiki.pages[k].terms}  # fmt: skip
    numbers = [n for k in order for n in wiki.pages[k].numbers]
    return Method(
        glossary=list(terms.values()), components=components, key_numbers=numbers
    ), sources


def _how_it_works(
    method: Method, sources: list[str], heard: str, minutes: int, llm: Model
) -> tuple[str, list[str]]:
    """The big picture, then one chapter per component. The big picture is written from the checked components,
    so it cannot skip a step; the chapters are written in order, each continuing the last. Word targets shrink to
    fit what is left of `minutes`, and are capped."""
    components = method.components
    picture = ask_until(_big_picture, llm, spoken_problems, clean=spell_numbers, heard=heard, glossary=method.glossary, components=[c for c in components if not c.inside])  # fmt: skip
    big_picture = f"{_overview(method)}\n\n{picture.strip()}"
    heard += f"\n\n{big_picture}"
    budget = minutes * WORDS_PER_MINUTE - len(heard.split())
    scale = min(1, max(budget, 0) / max(sum(c.words for c in components), 1))
    parts: list[str] = []
    for c, source in zip(components, sources):
        brief = Brief(
            component=c,
            outline=components,
            source=source,
            words=max(min(round(c.words * scale), MAX_PART_WORDS), 80),
            heard=heard,
            glossary=method.glossary,
            key_numbers=method.key_numbers,
        )
        parts.append(explain(brief, parts, llm))
    return big_picture, parts


def _source(numbers: list[int], chunks: list[str]) -> str:
    """The sections a component names, in its order, while they fit in MAX_SOURCE_CHARS. Invented numbers
    are dropped."""
    picked: list[str] = []
    for n in dict.fromkeys(n for n in numbers if 1 <= n <= len(chunks)):
        if picked and sum(map(len, picked)) + len(chunks[n - 1]) > MAX_SOURCE_CHARS:
            break
        picked.append(chunks[n - 1])
    return "\n\n".join(picked)[:MAX_SOURCE_CHARS]


def _headings(chunk: str) -> str:
    """Every heading in a section, e.g. "3.3 ENERGY TRANSFORMER / 3.3.1 SCORING RULES"; a split section's
    later pieces have none."""
    found = [line.lstrip("# ") for line in chunk.splitlines() if line.startswith("#")]
    return " / ".join(found) or "(continued)"


def _overview(method: Method) -> str:
    names = [c.name for c in method.components if not c.inside]
    return f"Here is how it works. The method has {_number(len(names))} piece{'s' * (len(names) > 1)}: {_listed(names)}."


def _capped(names: list[str]) -> list[str]:
    return names[:MAX_NAMED] + [f"{_number(len(names) - MAX_NAMED)} others"] * (len(names) > MAX_NAMED)  # fmt: skip


def _listed(items: list[str]) -> str:
    return f"{', '.join(items[:-1])} and {items[-1]}" if len(items) > 1 else items[0]


def _section(markdown: str, name: str) -> str:
    """The text under the heading `name` (a regex; numbering and case ignored), up to the next heading."""
    match = re.search(rf"(?ims)^#+\s*[\d.]*\s*{name}\b[^\n]*$(.*?)(?=^#|\Z)", markdown)
    return match.group(1).strip()[:MAX_SECTION_CHARS] if match else ""


def _copied(original: str, spoken: str) -> str:
    """The first run of COPIED_WORDS words of `spoken` that is also in `original`, or ""."""
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # noqa: E731
    source, said = " " + " ".join(words(original)) + " ", words(spoken)
    runs = (
        " ".join(said[i : i + COPIED_WORDS])
        for i in range(len(said) - COPIED_WORDS + 1)
    )
    return next((r for r in runs if f" {r} " in source), "")


def _number(n: int) -> str:
    return "one two three four five six seven eight nine ten".split()[n - 1] if 0 < n <= 10 else str(n)  # fmt: skip

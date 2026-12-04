"""A wiki of one paper: a page per part of its method, and a pipeline page that orders them, built from the
paper's section tree (paper.py) by narrow calls, then checked in code.

1. Each section is tagged method, context or evaluation.
2. Topics: each method section lists the topics it covers. One call collates them into parts, where a part may be
   inside another (the paper's own nesting); each topic is then filed under one part.
3. One call walks the data from the raw input to the final result, step by step; each step is assigned to a part,
   which must cover it, so the steps between parts (a transform in, a transform back out) are on some page.
4. Each part gets a page written from the full text of its sections, citing their anchors; a part with parts
   inside it gets the overview, and they get the detail.
5. One call orders the top-level pages as data flows through them.
6. Code checks the wiki: every method section covered, every link and anchor real, every quoted reason in the source.
"""

import re
from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model, field_validator
from pydantic_ai.models import Model

from teacher.judge import _quoted
from teacher.llm import agent, ask, ask_until, parallel
from teacher.paper import Section
from teacher.part import MAX_SOURCE_CHARS


class Tag(BaseModel):
    kind: Literal["method", "context", "evaluation"]
    about: str = Field(description="One plain sentence: what the section covers.")


class Topic(BaseModel):
    name: str
    summary: str


class Topics(BaseModel):
    topics: list[Topic]


class Collated(Topic):
    sections: list[str]
    pieces: list[str] = []  # names of the parts inside this one

    @field_validator("sections")
    @classmethod
    def plain(cls, sections: list[str]) -> list[str]:
        return [s.strip("/#§ ") for s in sections]  # "/3.1" for "3.1"


class Parts(BaseModel):
    parts: list[Collated] = Field(json_schema_extra={"maxItems": 12})


class Part(Topic):
    members: list[int] = []  # numbers of the topics filed under it, from 1
    inside: str = ""  # the name of the part it is a piece of; empty at the top level
    sections: list[str] = []  # the sections the collator gave it


class Term(BaseModel):
    name: str
    meaning: str


class Page(BaseModel):
    what: str
    why: str = ""
    why_quote: str = ""
    intuition: str
    inputs: str
    outputs: str
    hands_to: list[str]
    steps: list[str] = Field(json_schema_extra={"maxItems": 5})
    terms: list[Term]
    numbers: list[str] = Field(json_schema_extra={"maxItems": 3})
    sources: list[str]


class Step(BaseModel):
    name: str = Field(description="A short name, e.g. 'short-time Fourier transform'.")
    does: str = Field(
        description="One sentence: what happens to the data at this step."
    )
    anchor: str = Field(
        description="The anchor of the paragraph that says it, e.g. 'p2.b7'."
    )


class Walk(BaseModel):
    steps: list[Step] = Field(json_schema_extra={"maxItems": 12})


class Job(BaseModel):
    job: bool


class Link(BaseModel):
    source: str
    target: str
    carries: str


class Pipeline(BaseModel):
    order: list[str]
    links: list[Link]
    result: str = ""


@dataclass
class Wiki:
    sections: list[Section]  # every section with text, in order
    tags: list[Tag]
    parts: list[Part]
    homes: list[list[Section]]  # for each part, the sections its page is written from
    pages: list[Page]
    pipeline: Pipeline
    problems: list[str]
    walk: list[dict] = field(
        default_factory=list
    )  # the data's steps, each with its section and owning part

    def ordered(self) -> list[int]:
        """The parts' numbers in reading order: the top-level parts in the pipeline's order (any it left out
        last), each followed by the parts inside it, in the collator's order."""
        names = [p.name for p in self.parts]
        top = [names.index(n) for n in dict.fromkeys(self.pipeline.order) if n in names and not self.parts[names.index(n)].inside]  # fmt: skip
        top += [k for k, p in enumerate(self.parts) if not p.inside and k not in top]

        def under(k: int) -> list[int]:
            return [k] + [j for c, p in enumerate(self.parts) if p.inside == names[k] for j in under(c)]  # fmt: skip

        return [j for k in top for j in under(k)]


SETTINGS = re.compile(
    r"\b(config|setting|setup|hyper-?param|implementation detail|analysis|theorem|corollary|proof)",
    re.I,
)  # not a part
NONE = "none of these"  # the filer's answer for a topic that does a job no part does
_tagger = agent("wiki/tag", Tag)
_finder = agent("wiki/topics", Topics)
_collator = agent("wiki/collate", Parts, thinks=True)
_job_checker = agent("wiki/job", Job)
_writer = agent("wiki/page", Page, thinks=True)
_orderer = agent("wiki/pipeline", Pipeline, thinks=True)
_walker = agent("wiki/walk", Walk, thinks=True)
MAX_WALK_CHARS = 40000  # about 10k tokens of the method and context sections
WIKI_PARTS = False  # the old topic/collate/file/job/page/pipeline path; off: build only tags the sections


def build(top: list[Section], llm: Model) -> Wiki:
    sections = [s for t in top for s in t.walk() if s.blocks]
    tags = parallel(lambda s: ask(_tagger, llm, Tag(kind="method", about=""), number=s.number, title=s.title, text=s.text()), sections)  # fmt: skip
    method = [s for s, t in zip(sections, tags) if t.kind == "method"]
    if not WIKI_PARTS:
        return Wiki(sections, tags, [], [], [], Pipeline(order=[], links=[]), [])
    topics = parallel(lambda s: ask(_finder, llm, Topics(topics=[]), number=s.number, title=s.title, text=s.text()).topics, method)  # fmt: skip
    named = [{"name": f.name, "summary": f.summary, "section": s.id} for s, fs in zip(method, topics) for f in fs]  # fmt: skip
    about = {s.id: t.about for s, t in zip(sections, tags)}
    parts = _parts(method, about, topics, named, llm)
    covers = [[named[m - 1] for m in p.members if 0 < m <= len(named)] for p in parts]
    # a part's page is written from the sections of its topics, or, with none filed, the sections the collator gave it
    homes = [[s for s in method if s.id in ({n["section"] for n in ns} or set(p.sections))] for p, ns in zip(parts, covers)]  # fmt: skip
    walk = _walk([s for s, t in zip(sections, tags) if t.kind != "evaluation"], parts, llm)  # fmt: skip
    for step in walk:
        k = next(
            (k for k, p in enumerate(parts) if p.name == step["part"]), 0
        )  # a failed filing: the first part
        covers[k].append(step)
        homes[k] += [s for s in sections if s.id == step["section"] and s not in homes[k]]  # fmt: skip
    pages = parallel(lambda k: ask(_writer, llm, _empty(parts[k]), parts=parts, concept=parts[k], inside=parts[k].inside, pieces=[p for p in parts if p.inside == parts[k].name],
                                   covers=covers[k], sources=_sources(homes[k])[:MAX_SOURCE_CHARS]), range(len(parts)))  # fmt: skip
    top_pages = [{"name": p.name, **page.model_dump()} for p, page in zip(parts, pages) if not p.inside]  # fmt: skip
    pipeline = ask(_orderer, llm, Pipeline(order=[], links=[]), pages=top_pages)
    wiki = Wiki(sections, tags, parts, homes, pages, pipeline, [], walk)
    wiki.problems = check(wiki, method, named)
    return wiki


def _parts(method: list[Section], about: dict[str, str], topics: list[list[Topic]], named: list[dict], llm: Model) -> list[Part]:  # fmt: skip
    """The parts of the method, collated in one call from the sections' outline, each listing its sections and
    the parts inside it, if any; asked again if a method section is in none. A part that is only settings is
    dropped. Each topic is then filed under one of the parts that cover its section, by its own small call that
    may also answer "none of these". A "none" is checked by a yes/no call: a pipeline job no part does (preparing
    the input, turning the output into the result, a loss, training data) becomes a part, one per section;
    anything else is filed again without it."""
    outline = [{"number": s.id, "title": s.title, "about": about.get(s.id, ""), "names": [f.name for f in fs]} for s, fs in zip(method, topics)]  # fmt: skip

    def uncovered(p: Parts) -> list[str]:
        missing = [s.id for s in method if not any(s.id in part.sections for part in p.parts)]  # fmt: skip
        return [f"Sections {', '.join(missing)} are in no part: add each to the parts it describes, or add a part."] if missing else []  # fmt: skip

    collated = [p for p in ask_until(_collator, llm, uncovered, tries=3, fallback=Parts(parts=[]), sections=outline).parts if not SETTINGS.search(p.name)]  # fmt: skip
    parts = [
        Part(name=p.name, summary=p.summary, sections=p.sections) for p in collated
    ]
    names = [p.name for p in parts]
    for p, c in zip(
        parts, collated
    ):  # a part is inside the first part that lists it as a piece
        for q in parts:
            if q is not p and not q.inside and any(q.name in get_close_matches(piece, names, 1, 0.8) for piece in c.pieces):  # fmt: skip
                q.inside = p.name
    parts = parts or [Part(name=n["name"], summary=n["summary"], sections=[n["section"]]) for n in named]  # fmt: skip
    picks = _file(parts, named, llm, allow_none=True)
    jobs = parallel(lambda k: picks[k] == NONE and ask(_job_checker, llm, Job(job=False), **named[k]).job, range(len(named)))  # fmt: skip
    again = [k for k, (pick, job) in enumerate(zip(picks, jobs)) if pick == NONE and not job]  # fmt: skip
    for k, pick in zip(again, _file(parts, [named[k] for k in again], llm, allow_none=False)):  # fmt: skip
        picks[k] = pick
    first = {
        named[k]["section"]: named[k] for k, pick in enumerate(picks) if pick == NONE
    }  # one new part per section
    parts += [Part(name=n["name"], summary=n["summary"], sections=[n["section"]]) for n in first.values()]  # fmt: skip
    picks = [first[n["section"]]["name"] if pick == NONE else pick for n, pick in zip(named, picks)]  # fmt: skip
    for p in parts:
        p.members = [k for k, pick in enumerate(picks, start=1) if pick == p.name]
    return _nest(parts)


def _nest(parts: list[Part]) -> list[Part]:
    """The parts with a sound nesting: `inside` names another part and leads to the top without a loop, or is
    cleared. A part with no topics filed under it is kept only if a part inside it is kept."""
    by_name = {p.name: p for p in parts}
    for p in parts:
        p.inside = p.inside if p.inside in by_name and p.inside != p.name else ""
    for p in parts:
        q, hops = p, 0
        while q.inside and hops <= len(parts):
            q, hops = by_name[q.inside], hops + 1
        p.inside = "" if q.inside else p.inside  # a loop
    keep = {p.name for p in parts if p.members}
    for p in [p for p in parts if p.name in keep]:
        while p.inside:
            keep.add(p.inside)
            p = by_name[p.inside]
    return [p for p in parts if p.name in keep]


def _walk(sections: list[Section], parts: list[Part], llm: Model) -> list[dict]:
    """The data's steps from raw input to final result, from the method and context sections, each with the
    section its anchor is in and the part it is filed under (one small call each)."""
    if not parts:
        return []
    text = "\n\n".join(f"## {s.number} {s.title}\n\n{s.text(anchors=True)}" for s in sections)[:MAX_WALK_CHARS]  # fmt: skip
    steps = ask(_walker, llm, Walk(steps=[]), sources=text).steps
    where = {b.anchor: s.id for s in sections for b in s.blocks}
    named = [{"name": s.name, "summary": s.does, "section": where.get(s.anchor.strip("[] "), "")} for s in steps]  # fmt: skip
    return [n | {"part": p} for n, p in zip(named, _file(parts, named, llm, allow_none=False))]  # fmt: skip


def _file(
    parts: list[Part], named: list[dict], llm: Model, allow_none: bool
) -> list[str]:
    """Each topic's part, by one small call each, choosing among the parts that cover its section (all parts if
    none does), or "none of these" if allowed."""

    def file(n: dict) -> str:
        options = [p for p in parts if n["section"] in p.sections] or parts
        choice = create_model("Filed", part=(Literal[(*(p.name for p in options), *([NONE] if allow_none else []))], ...))  # type: ignore[valid-type]  # fmt: skip
        if len(options) == 1 and not allow_none:
            return options[0].name
        return ask(agent("wiki/file", choice), llm, choice.model_construct(part=""), parts=options, allow_none=allow_none, **n).part  # fmt: skip

    return parallel(file, named)


def check(wiki: Wiki, method: list[Section], named: list[dict]) -> list[str]:
    """What the wiki gets wrong that code can see."""
    names = {p.name for p in wiki.parts}
    covered = {s.id for home in wiki.homes for s in home}
    filed = {m for p in wiki.parts for m in p.members}
    problems = [f"Method section {s.id} ({s.title}) is on no page." for s in method if s.id not in covered]  # fmt: skip
    problems += [f"'{n['name']}' (section {n['section']}) was filed under no part." for k, n in enumerate(named, start=1) if k not in filed]  # fmt: skip
    for c, page, home in zip(wiki.parts, wiki.pages, wiki.homes):
        anchors = {b.anchor for s in home for b in s.blocks}
        page.sources = [a.strip("[] ") for a in page.sources]
        page.hands_to = [
            (get_close_matches(h, list(names), 1, 0.8) or [h])[0] for h in page.hands_to
        ]  # "blocks" for "block"
        problems += [f"{c.name}: hands to '{h}', which is not a part." for h in page.hands_to if h not in names]  # fmt: skip
        problems += [f"{c.name}: cites {a}, not in its sections." for a in page.sources if a not in anchors]  # fmt: skip
        if page.why and not _quoted(page.why_quote, _sources(home)):
            problems.append(f"{c.name}: its reason is not quoted from the source, so it is dropped.")  # fmt: skip
            page.why = ""
    order, top = wiki.pipeline.order, [p.name for p in wiki.parts if not p.inside]
    problems += [f"Pipeline: '{n}' is not a top-level part." for n in order if n not in top]  # fmt: skip
    problems += [f"Pipeline: '{n}' is missing." for n in top if n not in order]
    return problems


def write(wiki: Wiki, title: str, out: Path) -> None:
    """index.md, pipeline.md, parts/<slug>.md and sections/<id>.md under `out`."""
    for d in ("parts", "sections"):
        (out / d).mkdir(parents=True, exist_ok=True)
    order = wiki.ordered()
    what = {p.name: page.what for p, page in zip(wiki.parts, wiki.pages)}
    depth = {}
    for k in order:  # a part comes after the part it is inside
        depth[wiki.parts[k].name] = depth.get(wiki.parts[k].inside, -1) + 1
    for s, t in zip(wiki.sections, wiki.tags):
        (out / "sections" / f"{s.id}.md").write_text(f"# {s.number} {s.title}\n\n_{t.kind}: {t.about}_\n\n{s.text(anchors=True)}\n")  # fmt: skip
    for p, page, home in zip(wiki.parts, wiki.pages, wiki.homes):
        pieces = [q.name for q in wiki.parts if q.inside == p.name]
        (out / "parts" / f"{_slug(p.name)}.md").write_text(_page(p, page, home, pieces))
    links = "\n".join(f"- [[{x.source}]] → [[{x.target}]]: {x.carries}" for x in wiki.pipeline.links)  # fmt: skip
    top = [wiki.parts[k].name for k in order if not wiki.parts[k].inside]
    flow = "\n".join(f"{k}. [[{n}]]: {what[n]}" for k, n in enumerate(top, start=1))
    (out / "pipeline.md").write_text(f"# Pipeline\n\n{flow}\n\n## Hand-overs\n\n{links}\n\n## Result\n\n{wiki.pipeline.result}\n")  # fmt: skip
    sections = "\n".join(f"| [{s.id}](sections/{s.id}.md) | {s.title} | {t.kind} | {t.about} |" for s, t in zip(wiki.sections, wiki.tags))  # fmt: skip
    parts = "\n".join(f"{'  ' * depth[n]}- [{n}](parts/{_slug(n)}.md): {what[n]}" for n in (wiki.parts[k].name for k in order))  # fmt: skip
    problems = "\n".join(f"- {p}" for p in wiki.problems) or "None."
    (out / "index.md").write_text(f"# {title}\n\n[Pipeline](pipeline.md)\n\n## Parts of the method\n\n{parts}\n\n"
                                  f"## Sections\n\n| | Title | Kind | About |\n|---|---|---|---|\n{sections}\n\n## Problems found in code\n\n{problems}\n")  # fmt: skip


def _page(c: Part, p: Page, home: list[Section], pieces: list[str]) -> str:
    lines = [f"# {c.name}", "", p.what, ""]
    lines += [f"**A piece of:** [[{c.inside}]]", ""] if c.inside else []
    lines += [f"**Its pieces:** {', '.join(f'[[{n}]]' for n in pieces)}", ""] if pieces else []  # fmt: skip
    lines += [f"**Why.** {p.why}", "", f"> {p.why_quote}", ""] if p.why else []
    lines += [f"**Intuition.** {p.intuition}", "", f"**In:** {p.inputs}  ", f"**Out:** {p.outputs}  ",
              f"**Hands to:** {', '.join(f'[[{h}]]' for h in p.hands_to) or 'nothing'}", "", "## Naive implementation", ""]  # fmt: skip
    lines += [f"{k}. {s}" for k, s in enumerate(p.steps, start=1)]
    lines += ["", "## Terms", "", *(f"- **{t.name}**: {t.meaning}" for t in p.terms), "", "## Numbers", "", *(f"- {n}" for n in p.numbers)]  # fmt: skip
    lines += ["", "## Sources", "", *(f"- [{s.id} {s.title}](../sections/{s.id}.md)" for s in home), "", f"Anchors: {', '.join(p.sources)}", ""]  # fmt: skip
    return "\n".join(lines)


def _empty(c: Part) -> Page:
    """The page of a part whose page could not be written: its summary alone."""
    return Page(what=c.summary, intuition="", inputs="", outputs="", hands_to=[], steps=[], terms=[], numbers=[], sources=[])  # fmt: skip


def _sources(home: list[Section]) -> str:
    return "\n\n".join(
        f"## {s.number} {s.title}\n\n{s.text(anchors=True)}" for s in home
    )


def _slug(name: str) -> str:
    return re.sub(r"\W+", "-", name.lower()).strip("-")

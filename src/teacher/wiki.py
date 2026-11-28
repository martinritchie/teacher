"""A wiki of one paper: a page per part of its method, and a pipeline page that orders them, built from the
paper's section tree (paper.py) by narrow calls, then checked in code.

1. Each section is tagged method, context or evaluation.
2. Each method section lists the parts of the method it describes; one call merges names for the same part.
3. Each part gets a page written from the full text of the sections that named it, citing their anchors.
4. One call orders the pages as data flows through them.
5. Code checks the wiki: every method section covered, every link and anchor real, every quoted reason in the source.
"""

import re
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model
from pydantic_ai.models import Model

from teacher.judge import _quoted
from teacher.llm import agent, ask, parallel
from teacher.paper import Section


class Tag(BaseModel):
    kind: Literal["method", "context", "evaluation"]
    about: str = Field(description="One plain sentence: what the section covers.")


class Found(BaseModel):
    name: str
    summary: str


class Concepts(BaseModel):
    concepts: list[Found]


class Merged(Found):
    members: list[int]  # numbers of the found names, from 1


class Parts(BaseModel):
    parts: list[Found] = Field(json_schema_extra={"maxItems": 8})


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
    concepts: list[Merged]
    homes: list[list[Section]]  # for each concept, the method sections that named it
    pages: list[Page]
    pipeline: Pipeline
    problems: list[str]


_tagger = agent("wiki/tag", Tag)
_finder = agent("wiki/concepts", Concepts)
_chooser = agent("wiki/parts", Parts, thinks=True)
_writer = agent("wiki/page", Page, thinks=True)
_orderer = agent("wiki/pipeline", Pipeline, thinks=True)


def build(top: list[Section], llm: Model) -> Wiki:
    sections = [s for t in top for s in t.walk() if s.blocks]
    tags = parallel(lambda s: ask(_tagger, llm, Tag(kind="method", about=""), number=s.number, title=s.title, text=s.text()), sections)  # fmt: skip
    method = [s for s, t in zip(sections, tags) if t.kind == "method"]
    found = parallel(lambda s: ask(_finder, llm, Concepts(concepts=[]), number=s.number, title=s.title, text=s.text()).concepts, method)  # fmt: skip
    named = [{"name": f.name, "summary": f.summary, "section": s.id} for s, fs in zip(method, found) for f in fs]  # fmt: skip
    about = {s.id: t.about for s, t in zip(sections, tags)}
    concepts = _parts(method, about, found, named, llm)
    homes = [[s for s in method if any(named[m - 1]["section"] == s.id for m in c.members if 0 < m <= len(named))] for c in concepts]  # fmt: skip
    pages = parallel(lambda k: ask(_writer, llm, _empty(concepts[k]), parts=concepts, concept=concepts[k], sources=_sources(homes[k])), range(len(concepts)))  # fmt: skip
    named_pages = [{"name": c.name, **p.model_dump()} for c, p in zip(concepts, pages)]
    pipeline = ask(_orderer, llm, Pipeline(order=[], links=[]), pages=named_pages)
    wiki = Wiki(sections, tags, concepts, homes, pages, pipeline, [])
    wiki.problems = check(wiki, method, named)
    return wiki


def _parts(
    method: list[Section],
    about: dict[str, str],
    found: list[list[Found]],
    named: list[dict],
    llm: Model,
) -> list[Merged]:
    """The parts of the method, chosen in one call from the sections' outline; then each found name is put in one
    part by its own small call, whose answer can only be one of the parts' names."""
    outline = [{"number": s.number, "title": s.title, "about": about.get(s.id, ""), "names": [f.name for f in fs]} for s, fs in zip(method, found)]  # fmt: skip
    parts = ask(_chooser, llm, Parts(parts=[]), sections=outline).parts or [Found(name=n["name"], summary=n["summary"]) for n in named]  # fmt: skip
    choice = create_model(
        "Assignment", part=(Literal[tuple(p.name for p in parts)], ...)
    )  # type: ignore[valid-type]
    assigner = agent("wiki/assign", choice)
    unassigned = choice.model_construct(
        part=""
    )  # a reply that is no part's name; reported as dropped
    picks = parallel(
        lambda n: ask(assigner, llm, unassigned, parts=parts, **n).part, named
    )
    return [Merged(name=p.name, summary=p.summary, members=[k for k, pick in enumerate(picks, start=1) if pick == p.name]) for p in parts]  # fmt: skip


def check(wiki: Wiki, method: list[Section], named: list[dict]) -> list[str]:
    """What the wiki gets wrong that code can see."""
    names = {c.name for c in wiki.concepts}
    covered = {s.id for home in wiki.homes for s in home}
    merged = {m for c in wiki.concepts for m in c.members}
    problems = [f"Method section {s.id} ({s.title}) is on no page." for s in method if s.id not in covered]  # fmt: skip
    problems += [f"'{n['name']}' (section {n['section']}) was dropped in the merge." for k, n in enumerate(named, start=1) if k not in merged]  # fmt: skip
    for c, page, home in zip(wiki.concepts, wiki.pages, wiki.homes):
        anchors = {b.anchor for s in home for b in s.blocks}
        page.sources = [a.strip("[] ") for a in page.sources]
        page.hands_to = [
            (get_close_matches(h, list(names), 1, 0.8) or [h])[0] for h in page.hands_to
        ]  # "blocks" for "block"
        problems += [f"{c.name}: hands to '{h}', which is not a part." for h in page.hands_to if h not in names]  # fmt: skip
        problems += [f"{c.name}: cites {a}, not in its sections." for a in page.sources if a not in anchors]  # fmt: skip
        if page.why and not _quoted(page.why_quote, _sources(home)):
            problems.append(
                f"{c.name}: its reason is not quoted from the source, so it is dropped."
            )
            page.why = ""
    order = wiki.pipeline.order
    problems += [f"Pipeline: '{n}' is not a part." for n in order if n not in names]
    problems += [f"Pipeline: '{n}' is missing." for n in names if n not in order]
    return problems


def write(wiki: Wiki, title: str, out: Path) -> None:
    """index.md, pipeline.md, concepts/<slug>.md and sections/<id>.md under `out`."""
    for d in ("concepts", "sections"):
        (out / d).mkdir(parents=True, exist_ok=True)
    order = [n for n in wiki.pipeline.order if n in {c.name for c in wiki.concepts}]
    by_name = {
        c.name: (c, p, h) for c, p, h in zip(wiki.concepts, wiki.pages, wiki.homes)
    }
    for s, t in zip(wiki.sections, wiki.tags):
        (out / "sections" / f"{s.id}.md").write_text(f"# {s.number} {s.title}\n\n_{t.kind}: {t.about}_\n\n{s.text(anchors=True)}\n")  # fmt: skip
    for c, page, home in by_name.values():
        (out / "concepts" / f"{_slug(c.name)}.md").write_text(_page(c, page, home))
    links = "\n".join(
        f"- [[{x.source}]] → [[{x.target}]]: {x.carries}" for x in wiki.pipeline.links
    )
    flow = "\n".join(
        f"{k}. [[{n}]]: {by_name[n][1].what}" for k, n in enumerate(order, start=1)
    )
    (out / "pipeline.md").write_text(f"# Pipeline\n\n{flow}\n\n## Hand-overs\n\n{links}\n\n## Result\n\n{wiki.pipeline.result}\n")  # fmt: skip
    sections = "\n".join(f"| [{s.id}](sections/{s.id}.md) | {s.title} | {t.kind} | {t.about} |" for s, t in zip(wiki.sections, wiki.tags))  # fmt: skip
    concepts = "\n".join(f"- [{n}](concepts/{_slug(n)}.md): {by_name[n][1].what}" for n in order + [c.name for c in wiki.concepts if c.name not in order])  # fmt: skip
    problems = "\n".join(f"- {p}" for p in wiki.problems) or "None."
    (out / "index.md").write_text(f"# {title}\n\n[Pipeline](pipeline.md)\n\n## Parts of the method\n\n{concepts}\n\n"
                                  f"## Sections\n\n| | Title | Kind | About |\n|---|---|---|---|\n{sections}\n\n## Problems found in code\n\n{problems}\n")  # fmt: skip


def _page(c: Merged, p: Page, home: list[Section]) -> str:
    lines = [f"# {c.name}", "", p.what, ""]
    lines += [f"**Why.** {p.why}", "", f"> {p.why_quote}", ""] if p.why else []
    lines += [f"**Intuition.** {p.intuition}", "", f"**In:** {p.inputs}  ", f"**Out:** {p.outputs}  ",
              f"**Hands to:** {', '.join(f'[[{h}]]' for h in p.hands_to) or 'nothing'}", "", "## Naive implementation", ""]  # fmt: skip
    lines += [f"{k}. {s}" for k, s in enumerate(p.steps, start=1)]
    lines += ["", "## Terms", "", *(f"- **{t.name}**: {t.meaning}" for t in p.terms), "", "## Numbers", "", *(f"- {n}" for n in p.numbers)]  # fmt: skip
    lines += ["", "## Sources", "", *(f"- [{s.id} {s.title}](../sections/{s.id}.md)" for s in home), "", f"Anchors: {', '.join(p.sources)}", ""]  # fmt: skip
    return "\n".join(lines)


def _empty(c: Merged) -> Page:
    """The page of a part whose page could not be written: its summary alone."""
    return Page(what=c.summary, intuition="", inputs="", outputs="", hands_to=[], steps=[], terms=[], numbers=[], sources=[])  # fmt: skip


def _sources(home: list[Section]) -> str:
    return "\n\n".join(
        f"## {s.number} {s.title}\n\n{s.text(anchors=True)}" for s in home
    )


def _slug(name: str) -> str:
    return re.sub(r"\W+", "-", name.lower()).strip("-")

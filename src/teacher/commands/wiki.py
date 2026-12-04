"""`teacher wiki`: a paper as a wiki of its method, one page per part, in Markdown you can browse."""

import json
from pathlib import Path
from typing import Annotated

import typer

from teacher.llm import start_trace
from teacher.paper import from_markdown, from_mineru
from teacher.servers import serve_script_model
from teacher.settings import SCRIPT_MODEL
from teacher.source import _name_from, read_source
from teacher.wiki import build, write


def wiki(
    source: Annotated[
        str, typer.Argument(help="PDF path, PDF URL, arXiv abs URL, or blog post URL")
    ],
    out: Path = typer.Option(Path("out/wiki"), help="The wiki goes in <out>/<name>/"),
    model: str = typer.Option(SCRIPT_MODEL, help="Model that writes the wiki"),
    server: str = typer.Option(
        None, help="URL of a running `teacher serve`; skips starting vLLM"
    ),
):
    """Read the source (or reuse <out>/<name>/structure.json from an earlier run), tag its sections, find their topics,
    collate them into parts, write a page for each and a pipeline page that orders them, and list what code finds wrong."""
    folder = out / _name_from(source)
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / "structure.json"
    if cached.exists():
        title, top = from_mineru(json.loads(cached.read_text()))
    else:
        paper = read_source(source)
        if paper.structure:
            cached.write_text(json.dumps(paper.structure))
            title, top = from_mineru(paper.structure)
        else:
            title, top = paper.front.split("\n")[0], from_markdown(paper.markdown)
    start_trace(folder / "wiki.trace.jsonl")
    with serve_script_model(model, folder / "script-model.log", server) as llm:
        built = build(top, llm)
    write(built, title.split("\n")[0], folder)
    typer.echo(
        f"Wrote {folder}/index.md: {len(built.parts)} parts, {len(built.problems)} problem(s)"
    )

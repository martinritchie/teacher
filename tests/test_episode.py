"""The script of a `teacher run` episode (episode.py). No server is started: the script model is a pydantic-ai FunctionModel, and speech is a stub (see tests/conftest.py); the real tokenizer is in a functional test.

Flow under test:
1. Load the source (PDF path, PDF URL, arXiv URL, or blog post URL).
2. Split it into chunks of at most --chunk tokens.
3. The paper: its title, the authors by institution, and any thanks, from the front page (prompts/episode/credits.md).
4. Contributions: from what was heard, the introduction and the conclusion (prompts/episode/contributions.md).
5. Introduction: the abstract in other words, after what was heard (prompts/episode/introduction.md); one that copies a run of the abstract is written again, once.
6. Notes on each chunk (prompts/episode/section_notes.md), then an outline of the method, with thinking on, from every note and what was heard (prompts/episode/planner.md).
7. For each component of the outline:
   a. A detailer, with thinking on, rewrites the component's purpose, inputs, steps and outputs from the full text of its sections (prompts/episode/detailer.md).
   b. Write one spoken part from the outline, the detailed component, its sections, what was heard and the last sentences of the previous part (prompts/part/writer.md).
   c. A listener writes pseudocode from the narration alone (prompts/part/listener.md).
   d. A checker, with thinking on, compares the pseudocode with the component and its source (prompts/part/checker.md). If there are problems, write the part again with them. One rewrite at most.
8. Join the chapters (the paper, contributions, introduction, then the overview sentence and one part per component) as Markdown under `## ` headings; remove markup, split into paragraphs, and speak."""

import json
from functools import partial

import pytest

import teacher.episode as episode

from teacher.settings import SCRIPT_MODEL, WORDS_PER_MINUTE
from teacher.tts import chapters
from teacher.testing import (
    AUTHORS,
    BIG_PICTURE,
    CONTRIBUTIONS,
    CREDITS,
    INTRODUCTION,
    TITLE,
    PDF,
    PDF_MARKDOWN,
    SMALL_MODEL,
    block,
    chunk,
    component,
    invoke,
    paragraphs,
    run,
    source_of,
    targets,
)


def test_chunk_sets_the_source_tokens_for_each_call(
    llm, tts, tmp_path, unit, episode_run
):
    """--chunk is the quality limit, counted with the model's tokenizer (here, a word count). Sections over it are split, so a smaller value gives more chunks than the default."""
    run(PDF, "--out", tmp_path, "--no-audio", "--chunk", 150)
    small = llm.of("notes")
    assert all(len(chunk(c).split()) <= 150 for c in small) and unit == [SMALL_MODEL]
    assert 1 < len(episode_run.llm.of("notes")) < len(small)


@pytest.mark.functional
def test_chunks_fit_the_real_tokenizer():
    """The script model's real tokenizer, from the Hugging Face cache, keeps every chunk of the paper within --chunk."""
    from transformers import AutoTokenizer

    from teacher.episode import split_into_chunks

    tokens = AutoTokenizer.from_pretrained(SMALL_MODEL)
    assert tokens is not None
    chunks = split_into_chunks(PDF_MARKDOWN.read_text(), SMALL_MODEL, 500)
    assert len(chunks) > 30 and all(len(tokens.encode(c)) <= 500 for c in chunks)


def test_chunks_are_the_sources_sections(episode_run):
    """Each chunk is one section of the source, starting with its heading; a heading with no text of its own joins the next. The outline sees every heading."""
    llm = episode_run.llm
    notes, outline = llm.of("notes"), llm.of("outline")[0].prompt
    assert chunk(notes[0]).startswith(
        "# CONTINUOUS AUTOREGRESSIVE LANGUAGE MODELS\n\n## ABSTRACT"
    )  # a bare title
    assert "## 1 INTRODUCTION" not in chunk(notes[0])
    assert chunk(notes[1]).startswith("## 1 INTRODUCTION")
    assert 'heading="CONTINUOUS AUTOREGRESSIVE LANGUAGE MODELS / ABSTRACT"' in outline
    assert 'heading="2 AUTOENCODER / 2.1 HIGH-FIDELITY RECONSTRUCTION"' in outline


def test_the_paper_contributions_introduction_then_how_it_works(llm, tts, tmp_path):
    """The script is the paper's title and authors, the contributions, an introduction, the big picture (a
    sentence naming the method's pieces, then the planner's walk through it), then one part per piece, each a
    chapter."""
    llm.components = [component(1, [1]), component(2, [3])]
    run(PDF, "--out", tmp_path)
    overview = "Here is how it works. The method has two pieces: piece 1 and piece 2."
    assert paragraphs(tts) == [f"{TITLE}.", AUTHORS, "Context.", "Problem. Before. New.", INTRODUCTION, overview, BIG_PICTURE, "Part one.", "Intuition one.", "Implementation one.", "Part two.", "Intuition two.", "Implementation two."]  # fmt: skip
    script = (tmp_path / f"{PDF.stem}.md").read_text()
    assert chapters(script) == [("The paper", 0), ("Contributions", 2), ("Introduction", 4), ("The big picture", 5), ("Piece 1", 7), ("Piece 2", 10)]  # fmt: skip


def test_introduction_is_written_from_the_abstract_alone(episode_run):
    """The introducer sees only the text under the abstract heading."""
    abstract = block(episode_run.llm.of("introduction")[0].prompt, "abstract")
    assert "continuous" in abstract.lower() and "introduction" not in abstract.lower()


def test_introduction_hears_the_paper_and_its_contributions(episode_run):
    """The introducer hears the title, authors and contributions, so it can tie them together."""
    heard = block(episode_run.llm.of("introduction")[0].prompt, "heard")
    assert TITLE in heard and AUTHORS in heard and "Problem. Before. New." in heard


def test_introduction_that_copies_the_abstract_is_written_again(llm, tts, tmp_path):
    """The abstract is the authors' text: an introduction that copies eight of its words in a row is written
    again, once, told which, and the copy is never spoken."""
    copy = "We argue that overcoming this bottleneck requires a new design axis for LLM scaling."
    llm.introductions = [copy]
    run(PDF, "--out", tmp_path)
    first, second = llm.of("introduction")
    assert "copied from the abstract" in block(second.prompt, "problems")
    assert block(second.prompt, "draft") == copy and copy not in tts[0].script


def test_introduction_that_announces_itself_is_written_again(llm, tts, tmp_path):
    """Every word is spoken, so a line that announces the introduction sends it back."""
    llm.introductions = [
        "Here is the introduction for the research:\n\nLanguage models write one token at a time."
    ]
    run(PDF, "--out", tmp_path, "--no-audio")
    assert "Here is the introduction" in block(
        llm.of("introduction")[1].prompt, "problems"
    )


def test_authors_are_read_by_institution_from_the_front_page(episode_run):
    """The credits reader gets the PDF's first page, footnotes included; an author at two institutions is named
    at both, the second time with "also"."""
    front = block(episode_run.llm.of("credits")[0].prompt, "front")
    assert "Chenze Shao" in front and "Corresponding author" in front
    assert paragraphs(episode_run.tts)[1] == AUTHORS


def test_authors_with_no_institution_are_just_named(llm, tts, tmp_path):
    """A blog names no institutions: an author's own name or a web address given as one is dropped, and the
    authors are simply named."""
    llm.credits = [{"affiliations": [{"institution": "Chenze Shao", "authors": ["Chenze Shao", "Darren Li"]},
                                     {"institution": "shaochenze.github.io", "authors": ["Chenze Shao"]}], "thanks": "", "title": TITLE}]  # fmt: skip
    run(PDF, "--out", tmp_path)
    assert paragraphs(tts)[1] == "The authors are Chenze Shao and Darren Li."


def test_a_name_not_on_the_front_page_is_asked_again(llm, tts, tmp_path):
    """A name the front page does not print goes back as a problem, once."""
    llm.credits = [
        {
            "title": TITLE,
            "affiliations": [{"institution": "Nowhere", "authors": ["Ada Lovelace"]}],
            "thanks": "",
        }
    ]
    run(PDF, "--out", tmp_path, "--no-audio")
    assert "Ada Lovelace" in block(llm.of("credits")[1].prompt, "problems")


def test_a_title_not_on_the_front_page_is_asked_again(llm, tts, tmp_path):
    """A title word the front page does not print goes back as a problem, once."""
    llm.credits = [{**CREDITS, "title": "Continuous Autoregressive Banana Models"}]
    run(PDF, "--out", tmp_path, "--no-audio")
    assert "banana" in block(llm.of("credits")[1].prompt, "problems")


def test_thanks_are_said_only_if_the_front_page_thanks_someone(llm, tts, tmp_path):
    """The CALM front page thanks no one, so a thanks the model offers anyway is not spoken."""
    llm.credits = [{**CREDITS, "thanks": "The authors thank their cat."}]
    run(PDF, "--out", tmp_path)
    assert "cat" not in tts[0].script


def test_contributions_see_what_was_heard_the_introduction_and_conclusion(episode_run):
    """The contributions writer hears the title and authors and reads the paper's introduction and conclusion."""
    llm, tts = episode_run.llm, episode_run.tts
    prompt = llm.of("contributions")[0].prompt
    assert paragraphs(tts)[0] in block(prompt, "heard") and AUTHORS in block(
        prompt, "heard"
    )
    assert block(prompt, "introduction") and block(prompt, "conclusion")


def test_contributions_with_symbols_are_written_again(llm, tts, tmp_path):
    """Words with digits or symbols in the contributions go back as a problem, once."""
    llm.contributions = [{**CONTRIBUTIONS, "context": "Over 99.9% of it."}]
    run(PDF, "--out", tmp_path)
    first, second = llm.of("contributions")
    assert "<problems>" not in first.prompt and "99.9%" in block(
        second.prompt, "problems"
    )
    assert "Over 99.9% of it." not in tts[0].script


def test_outline_sees_every_note_and_what_was_heard(episode_run):
    """All notes come before the outline, which sees every note and the abstract and contributions."""
    llm = episode_run.llm
    notes, outline = llm.of("notes"), llm.of("outline")[0]
    assert llm.index(outline) == llm.index(notes[-1]) + 1
    assert all(f"Notes {k}." in outline.prompt for k in range(1, len(notes) + 1))
    assert "Problem. Before. New." in block(outline.prompt, "heard")


def test_each_part_gets_its_component_and_its_chunks(llm, tts, tmp_path):
    """Each part gets the sections its component names, in that order, invented numbers dropped."""
    llm.components = [component(1, [3, 1, 2]), component(2, [99, 0, 3])]
    run(PDF, "--out", tmp_path, "--no-audio")
    notes, parts = llm.of("notes"), llm.of("method")
    joined = "\n\n".join(chunk(notes[k]) for k in (2, 0, 1))
    assert source_of(parts[0]) == joined
    assert source_of(parts[1]) == chunk(notes[2])
    assert 'of "piece 2"' in parts[1].prompt and len(parts) == 2


def test_each_component_is_detailed_from_its_sections(llm, tts, tmp_path):
    """Before the big picture and the parts are written, every component's mechanism is rewritten from its sections,
    all at once; both get the rewrite. Name, sections and words stay the outline's."""
    llm.components = [component(1, [3]), component(2, [2])]
    run(PDF, "--out", tmp_path, "--no-audio")
    notes, details, parts = llm.of("notes"), llm.of("detail"), llm.of("method")
    assert [source_of(d) for d in details] == [chunk(notes[2]), chunk(notes[1])]
    assert (
        "1. Step 2." in details[1].prompt
        and "- piece 1: Purpose 1." in details[1].prompt
    )
    assert llm.index(details[-1]) < llm.index(
        parts[0]
    )  # every rewrite at once, before the first part
    assert (
        "1. Detailed step 2." in parts[1].prompt and "1. Step 2." not in parts[1].prompt
    )
    assert 'of "piece 2"' in parts[1].prompt
    picture = llm.of("big picture")[0]
    assert llm.index(details[-1]) < llm.index(picture) < llm.index(parts[0])
    assert (
        "1. Detailed step 1." in picture.prompt
        and "1. Detailed step 2." in picture.prompt
    )


def test_a_detail_with_no_valid_answer_keeps_the_outline(llm, tts, tmp_path):
    """A detailer reply that is not a component does not end the run: the outline's draft is used."""
    llm.components = [component(1, [1])]
    llm.details = [
        "not a component",
        "still not a component",
    ]  # the reply and its retry
    run(PDF, "--out", tmp_path, "--no-audio")
    assert "1. Step 1." in llm.of("method")[0].prompt


def test_part_sources_stop_at_the_size_limit(llm, tts, tmp_path, monkeypatch):
    """A component that names many sections gets them in order, up to MAX_SOURCE_CHARS (about four thousand tokens), so the writer and checker stay inside their window."""
    monkeypatch.setattr(
        episode, "MAX_SOURCE_CHARS", 3000
    )  # the short paper is under the real limit
    llm.components = [component(1, list(range(1, 30)))]
    run(PDF, "--out", tmp_path, "--no-audio")
    source = source_of(llm.of("method")[0])
    assert source.startswith(chunk(llm.of("notes")[0])) and 1500 < len(source) <= 3000


def test_word_targets_come_from_the_outline_capped(llm, tts, tmp_path):
    """Each part's word target is the outline's, capped at four hundred words; a long --minutes does not pad them."""
    llm.components = [component(1, [1], 100), component(2, [2], 600)]
    run(PDF, "--out", tmp_path, "--no-audio", "--minutes", 60)
    assert targets(llm) == [100, 400]


def test_minutes_shrinks_the_targets_to_fit(llm, tts, tmp_path):
    """If the outline's targets do not fit in what is left of --minutes after the opening chapters, they shrink in proportion."""
    llm.components = [component(1, [1], 200), component(2, [2], 400)]
    run(PDF, "--out", tmp_path, "--minutes", 3)
    heard = " ".join(paragraphs(tts)[:-6])
    left = 3 * WORDS_PER_MINUTE - len(heard.split())
    assert sum(targets(llm)) == pytest.approx(left, abs=3)
    assert targets(llm)[1] == pytest.approx(2 * targets(llm)[0], abs=1)


def test_only_the_outline_and_detail_think(episode_run):
    """Thinking is on for the outline and the check and off for everything else, each with Qwen3's sampling for its mode."""
    llm = episode_run.llm
    thinks = {p: s["extra_body"]["chat_template_kwargs"]["enable_thinking"] for p, s in llm.settings.items()}  # fmt: skip
    assert thinks == {"introduction": False, "credits": False, "contributions": False, "notes": False, "outline": True, "detail": True, "big picture": False, "method": False, "intuition": False, "implementation": False}  # fmt: skip


def test_run_with_a_claude_model_chunks_with_the_local_tokenizer(
    llm, tts, tmp_path, unit
):
    """An API model has no local tokenizer: chunking for a Claude run counts tokens with the local script model's."""
    result = invoke(
        PDF, "--out", tmp_path, "--model", "claude-sonnet-5-5", "--no-audio"
    )
    assert result.exit_code == 0, result.output
    assert llm.started == 0 and {c.model for c in llm} == {
        "claude-sonnet-5-5"
    }  # no vLLM server was started
    assert unit == [SCRIPT_MODEL]


def test_a_paper_with_structure_is_planned_from_its_wiki(
    llm, tts, tmp_path, monkeypatch
):
    """With MinerU's typed blocks, the method comes from a wiki of the paper: no notes, planner or detailer; one
    chapter per part, in the pipeline's order, each written from its page and its own sections' text."""
    from teacher import source
    from teacher.testing import MINERU_RESULT, SHORT_MARKDOWN

    monkeypatch.setattr(
        source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), MINERU_RESULT)
    )
    monkeypatch.setattr("teacher.wiki.WIKI_PARTS", True)  # the old parts path
    run(PDF, "--out", tmp_path, "--no-audio", "--no-spine")
    assert not llm.of("notes") and not llm.of("outline") and not llm.of("detail")
    assert [t for t, _ in chapters((tmp_path / f"{PDF.stem}.md").read_text())][3:] == ["The big picture", "Part 3", "Part 2.1.1", "Part 2.1", "Part 2"]  # fmt: skip
    first = llm.of("method")[0]
    assert (
        "Purpose: What 4." in first.prompt
        and source_of(first) == "## 3 RESULTS\n\nIt works."
    )


def test_each_step_of_the_walk_is_covered_by_the_page_of_its_part(
    llm, tts, tmp_path, monkeypatch
):
    """The walker follows the data from input to result; each step goes to one part, whose page must cover it."""
    from teacher import source
    from teacher.testing import MINERU_RESULT, SHORT_MARKDOWN

    monkeypatch.setattr(
        source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), MINERU_RESULT)
    )
    monkeypatch.setattr("teacher.wiki.WIKI_PARTS", True)  # the old parts path
    run(PDF, "--out", tmp_path, "--no-audio", "--no-spine")
    assert len(llm.of("walk")) == 1
    assert (
        sum("the transform in" in block(c.prompt, "covers") for c in llm.of("page"))
        == 1
    )


def test_a_part_inside_another_follows_it_and_is_left_out_of_the_pipeline(
    llm, tts, tmp_path, monkeypatch
):
    """The collator may put a part inside another. The pipeline orders the top-level parts only; a part's pieces
    come straight after it, and its page is told what they are."""
    from teacher import source
    from teacher.testing import MINERU_RESULT, SHORT_MARKDOWN

    monkeypatch.setattr(
        source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), MINERU_RESULT)
    )
    monkeypatch.setattr("teacher.wiki.WIKI_PARTS", True)  # the old parts path
    llm.inside = {"part 2.1.1": "part 2.1"}
    run(PDF, "--out", tmp_path, "--no-audio", "--no-spine")
    assert [t for t, _ in chapters((tmp_path / f"{PDF.stem}.md").read_text())][4:] == ["Part 3", "Part 2.1", "Part 2.1.1", "Part 2"]  # fmt: skip
    assert 'name="part 2.1.1"' not in llm.of("pipeline")[0].prompt
    pieces = [
        block(c.prompt, "pieces") for c in llm.of("page") if "<pieces>" in c.prompt
    ]
    assert pieces == ["- part 2.1.1: Does."]
    assert "three pieces" in (tmp_path / f"{PDF.stem}.md").read_text()


STEPS = (("i1", "inference", "band_split into 2 bands", "p0.b3"), ("i2", "inference", "the mask", "p0.b5"), ("t1", "training", "the loss", "p1.b1"))  # fmt: skip


def spine_run(llm, tmp_path, monkeypatch, walk=STEPS):
    """A `teacher run` of the structured paper with faked walk steps (three by default); the script."""
    from teacher import source
    from teacher.testing import MINERU_RESULT, SHORT_MARKDOWN
    from teacher.walk import Step

    monkeypatch.setattr(source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), MINERU_RESULT))  # fmt: skip
    walked = []

    def steps(sections, llm, tagged=False):
        walked.append(tagged)
        return [Step(id=i, phase=p, name=n, input="x", does=f"Does {n}.", output="y", anchors=[a]) for i, p, n, a in
                walk]  # fmt: skip

    monkeypatch.setattr(episode.walk, "steps", steps)
    monkeypatch.setattr(
        episode, "missing", partial(episode.missing, votes=1)
    )  # one vote per item keeps it quick
    run(PDF, "--out", tmp_path, "--no-audio")
    assert walked == [True]  # the sections were tagged once, by the wiki
    return (tmp_path / f"{PDF.stem}.md").read_text()


def test_with_spine_the_method_is_one_chapter_per_walk_step(llm, tts, tmp_path, monkeypatch):  # fmt: skip
    """With the paper's sections, after the opening chapters comes the path of the data, said by code, then one
    chapter per walk step in order, each written by the step writer with the note of the step before. Step names
    are spoken: numbers in words, no symbols."""
    script = spine_run(llm, tmp_path, monkeypatch)
    assert [t for t, _ in chapters(script)] == ["The paper", "Contributions", "Introduction", "The big picture", "Band split into two bands", "The mask", "The loss"]  # fmt: skip
    assert "Here is the path the data takes. First, band split into two bands. Finally, the mask. Training comes after that: the loss." in script  # fmt: skip
    writes = llm.of("step writer")
    assert len(writes) == 3 and "The data now: The data after step one" in writes[1].prompt and not llm.of("outline") and not llm.of("big picture")  # fmt: skip


def test_with_spine_a_segment_missing_an_item_is_rewritten_once(llm, tts, tmp_path, monkeypatch):  # fmt: skip
    """A segment the coverage check finds an item missing from is written again, once, told what is missing; the
    rewrite is checked too, and kept unless it misses more. Both counts go to the trace."""
    llm.verdict = "missing"
    spine_run(llm, tmp_path, monkeypatch)
    writes = llm.of("step writer")
    assert len(writes) == 6 and "does not say what goes in" in writes[-1].prompt
    trace = (tmp_path / f"{PDF.stem}.trace.jsonl").read_text()
    counts = next(json.loads(line)["coverage_counts"] for line in trace.splitlines() if "coverage_counts" in line)  # fmt: skip
    assert list(counts) == ["i1", "i2", "t1"] and all(b == a >= 3 for b, a in counts.values())  # fmt: skip
    phases = [c.phase for c in llm]
    rewrote = [k for k, p in enumerate(phases) if p == "step writer"][3]
    assert 2 * phases[rewrote:].count("coverage") == phases.count(
        "coverage"
    )  # the rewrites are checked as the drafts were


def test_with_spine_an_empty_walk_falls_back_to_the_old_path(llm, tts, tmp_path, monkeypatch):  # fmt: skip
    """A walk with no steps would leave the method silent: it is recorded, and the planner writes the method."""
    script = spine_run(llm, tmp_path, monkeypatch, walk=())
    assert llm.of("outline") and not llm.of("step writer") and "## The big picture" in script  # fmt: skip
    assert "The walk found no steps" in (tmp_path / f"{PDF.stem}.trace.jsonl").read_text()  # fmt: skip


def test_no_spine_keeps_the_wiki_parts(llm, tts, tmp_path, monkeypatch):
    """--no-spine writes the old layout from the paper's sections: the big picture, then one chapter per wiki part."""
    from teacher import source
    from teacher.testing import MINERU_RESULT, SHORT_MARKDOWN

    monkeypatch.setattr(source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), MINERU_RESULT))  # fmt: skip
    run(PDF, "--out", tmp_path, "--no-audio", "--no-spine")
    assert not llm.of("step writer") and llm.of("page")
    assert [t for t, _ in chapters((tmp_path / f"{PDF.stem}.md").read_text())][3:5] == ["The big picture", "Part 3"]  # fmt: skip

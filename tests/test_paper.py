"""A paper as a tree of sections of typed blocks (paper.py)."""

from teacher.paper import from_markdown, from_mineru


def block(kind, index, text, **extra):
    return {
        "type": kind,
        "index": index,
        "content": [{"type": "text", "content": text}],
        **extra,
    }


RESULT = {"pages": [
    {"page_idx": 0, "blocks": [
        block("doc_title", 0, "A Paper"), block("text", 1, "Ada Lovelace"),
        block("paragraph_title", 2, "2. METHOD"), block("text", 3, "Overview."),
        block("paragraph_title", 4, "2.1. Encoder"),
        {"type": "text", "index": 5, "content": [{"type": "text", "content": "Maps "}, {"type": "equation_inline", "content": "x"}, {"type": "text", "content": " to z."}]},
        block("aside_text", 6, "arXiv:0000"),
    ]},
    {"page_idx": 1, "blocks": [
        block("paragraph_title", 0, "2.1.1. Layers"), block("text", 1, "Two layers."),
        block("paragraph_title", 2, "3. RESULTS"), block("text", 3, "It works."),
        block("paragraph_title", 4, "4. REFERENCES"), block("ref_text", 5, "[1] Someone."),
    ]},
]}  # fmt: skip


def test_sections_nest_by_their_numbers_and_stop_at_the_references():
    front, top = from_mineru(RESULT)
    assert front == "A Paper\nAda Lovelace"
    assert [(s.number, s.title) for s in top] == [("2", "METHOD"), ("3", "RESULTS")]
    encoder = top[0].children[0]
    assert (encoder.title, [c.number for c in encoder.children]) == (
        "Encoder",
        ["2.1.1"],
    )
    assert [s.number for s in top[0].walk()] == ["2", "2.1", "2.1.1"]


def test_blocks_keep_their_anchor_kind_and_inline_maths():
    encoder = from_mineru(RESULT)[1][0].children[0]
    assert [(b.anchor, b.kind, b.text) for b in encoder.blocks] == [
        ("p0.b5", "text", "Maps $x$ to z.")
    ]
    assert encoder.text(anchors=True) == "[p0.b5] Maps $x$ to z."


def test_a_post_is_split_at_its_markdown_headings():
    top = from_markdown(
        "Intro text.\n\n## 1 Setup\n\nFirst.\n\n### 1.1 Detail\n\nSecond."
    )
    assert [(s.title, s.text()) for s in top] == [
        ("Opening", "Intro text."),
        ("Setup", "First."),
    ]
    assert top[1].children[0].text(anchors=True) == "[p0.b2] Second."

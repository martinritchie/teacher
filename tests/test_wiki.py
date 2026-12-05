"""A wiki of one paper (wiki.py): the checks code makes on what the model wrote."""

from teacher.paper import Block, Section
from teacher.wiki import Page, Part, Pipeline, Tag, Wiki, _nest, check


def page(**kw):
    return Page(**{"what": "W.", "intuition": "", "inputs": "", "outputs": "", "hands_to": [], "steps": [], "terms": [], "numbers": [], "sources": []} | kw)  # fmt: skip


def test_check_finds_gaps_bad_links_and_unquoted_reasons():
    """An uncovered method section, an unfiled topic, an anchor outside a part's sections, a reason the source does
    not say (dropped), and a part missing from the pipeline are problems; near-miss links and bracketed anchors
    are fixed."""
    a = Section(
        "2",
        "Encoder",
        [Block("p0.b1", "text", "The encoder is small because memory is short.")],
    )
    b = Section("3", "Loss", [Block("p0.b2", "text", "The loss compares samples.")])
    encoder = page(hands_to=["the losses"], sources=["[p0.b1]", "p0.b2"], why="Memory.", why_quote="because memory is short")  # fmt: skip
    loss = page(why="Speed.", why_quote="it is fast")
    parts = [Part(name="the encoder", summary="", members=[1]), Part(name="the loss", summary="", members=[])]  # fmt: skip
    wiki = Wiki([a, b], [Tag(kind="method", about="")] * 2, parts, [[a], []], [encoder, loss], Pipeline(order=["the encoder"], links=[]), [])  # fmt: skip
    named = [{"name": "encoder", "section": "2"}, {"name": "loss", "section": "3"}]
    problems = check(wiki, [a, b], named)
    assert problems == [
        "Method section 3 (Loss) is on no page.",
        "'loss' (section 3) was filed under no part.",
        "the encoder: cites p0.b2, not in its sections.",
        "the loss: its reason is not quoted from the source, so it is dropped.",
        "Pipeline: 'the loss' is missing.",
    ]
    assert (
        encoder.hands_to == ["the loss"] and encoder.why == "Memory." and loss.why == ""
    )


def test_nesting_is_made_sound_and_an_empty_part_is_kept_only_for_its_pieces():
    """`inside` must name another part and reach the top: an unknown name or a loop is cleared. A part with no
    topics stays if a part inside it has some; otherwise it is dropped."""

    def part(name, inside="", members=()):
        return Part(name=name, summary="", inside=inside, members=list(members))

    parts = _nest([part("block"), part("attention", "block", [1]), part("loss", "nowhere", [2]),
                   part("a", "b", [3]), part("b", "a", [4]), part("empty")])  # fmt: skip
    assert [(p.name, p.inside) for p in parts] == [("block", ""), ("attention", "block"), ("loss", ""), ("a", ""), ("b", "a")]  # fmt: skip

"""A wiki of one paper (wiki.py): the checks code makes on what the model wrote."""

from teacher.paper import Block, Section
from teacher.wiki import Merged, Page, Pipeline, Tag, Wiki, check


def page(**kw):
    return Page(**{"what": "W.", "intuition": "", "inputs": "", "outputs": "", "hands_to": [], "steps": [], "terms": [], "numbers": [], "sources": []} | kw)  # fmt: skip


def test_check_finds_gaps_bad_links_and_unquoted_reasons():
    """An uncovered method section, a dropped name, an anchor outside a part's sections, a reason the source does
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
    concepts = [Merged(name="the encoder", summary="", members=[1]), Merged(name="the loss", summary="", members=[])]  # fmt: skip
    wiki = Wiki([a, b], [Tag(kind="method", about="")] * 2, concepts, [[a], []], [encoder, loss], Pipeline(order=["the encoder"], links=[]), [])  # fmt: skip
    named = [{"name": "encoder", "section": "2"}, {"name": "loss", "section": "3"}]
    problems = check(wiki, [a, b], named)
    assert problems == [
        "Method section 3 (Loss) is on no page.",
        "'loss' (section 3) was dropped in the merge.",
        "the encoder: cites p0.b2, not in its sections.",
        "the loss: its reason is not quoted from the source, so it is dropped.",
        "Pipeline: 'the loss' is missing.",
    ]
    assert (
        encoder.hands_to == ["the loss"] and encoder.why == "Memory." and loss.why == ""
    )

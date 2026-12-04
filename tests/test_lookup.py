"""The lookup (lookup.py): a step's own blocks plus the nearby blocks judged about it, with the blocks that finish
their sentences, in paper order, under a token cap; and its keys."""

from types import SimpleNamespace

import teacher.lookup as lookup_mod
import teacher.servers as servers
from teacher.lookup import _followers, covers, found, keys, lookup
from teacher.paper import Block, Section
from teacher.testing import SMALL_MODEL, cli

SECTIONS = [
    Section("2", "Method", [Block("p0.b1", "text", "We split the spectrogram into bands."), Block("p0.b2", "page_footnote", "Equal contribution")]),
    Section("2.1", "Attention", [Block("p0.b3", "text", "Attention mixes the"), Block("p0.b4", "image", "Fig. 1."),
                                 Block("p0.b5", "text", "frames of each band."), Block("p0.b6", "text", "Masks are estimated per band.")]),
    Section("2.2", "Loss", [Block("p1.b1", "text", "The loss is an L1 distance.")]),
    Section("3", "Results", [Block("p1.b2", "text", "It works.")]),
    Section("4", "Band Layout", [Block("p1.b3", "text", "Bands are narrow at low frequencies.")]),
]  # fmt: skip
STEP = SimpleNamespace(id="i1", name="band split", input="x", does="Splits.", output="y", anchors=["p0.b6"])  # fmt: skip


def anchors(llm, step=STEP):
    return [b.anchor for b in lookup(step, SECTIONS, servers.served(SMALL_MODEL, ""))]


def test_blocks_judged_about_the_step_come_back_in_paper_order_with_followers(llm):
    llm.picks = ["p1.b3", "p0.b3"]
    assert anchors(llm) == ["p0.b3", "p0.b5", "p0.b6", "p1.b3"]


def test_only_nearby_sections_or_those_sharing_a_word_with_the_step_are_judged(llm):
    """Neighbours of the step's own section and "Band Layout", and the step's own block; not "Results" or captions."""
    anchors(llm)
    judged = {c.prompt.split('anchor="')[1].split('"')[0] for c in llm.of("about")}
    assert judged == {"p0.b1", "p0.b3", "p0.b5", "p0.b6", "p1.b1", "p1.b3"}


def test_own_anchors_judged_unrelated_are_dropped_but_one_is_always_kept(llm):
    two = SimpleNamespace(**{**vars(STEP), "anchors": ["p1.b1", "p0.b6"]})
    llm.picks = ["p0.b6"]
    assert anchors(llm, two) == ["p0.b6"]
    llm.picks = []
    assert anchors(llm, two) == ["p1.b1"]


def test_own_anchors_are_kept_and_unknown_ones_dropped(llm):
    assert anchors(
        llm, SimpleNamespace(**{**vars(STEP), "anchors": ["p0.b6", "p9.b9"]})
    ) == ["p0.b6"]


def test_the_token_cap_drops_the_last_picks(llm, monkeypatch):
    monkeypatch.setattr(lookup_mod, "MAX_LOOKUP_TOKENS", 20)
    llm.picks = [
        "p0.b1",
        "p0.b3",
    ]  # the second, with its follower, would go over the cap
    assert anchors(llm) == ["p0.b1", "p0.b6"]


def test_followers_only_finish_a_sentence_and_stop_at_two():
    flow = [Block("a", "text", "We define the"), Block("b", "text", "loss by its"), Block("c", "text", "terms and"),
            Block("d", "text", "more."), Block("e", "text", "It is applied as:"), Block("f", "equation", "y = f(x)"),
            Block("g", "text", "where f is a net.")]  # fmt: skip
    follow = _followers([Section("1", "Method", flow)])
    assert (
        follow["a"] == ["b", "c"]
        and follow["d"] == []
        and follow["e"] == []
        and follow["f"] == ["g"]
    )


def test_keys_are_only_terms_found_in_the_blocks(llm):
    """Whole words match, ignoring case, punctuation and a plural "s"; a reply with no term in the blocks is asked again once."""
    llm.terms = [["band split"], ["Bands", "rotary embedding"]]
    assert keys(STEP, SECTIONS[0].blocks, servers.served(SMALL_MODEL, "")) == ["Bands"]
    assert "band split" in llm.of("keys")[1].prompt and len(llm.of("keys")) == 2
    llm.terms = [
        ["Rot(·)", "x2", "of"],
        ["Rot(·)"],
    ]  # symbols, digits or no 3-letter word: never said, so dropped
    assert keys(STEP, SECTIONS[0].blocks, servers.served(SMALL_MODEL, "")) == []
    assert len(llm.of("keys")) == 4
    assert found([" ", "Spectrograms", "split, the", "band", "and"], SECTIONS[0].blocks) == ["Spectrograms", "split, the", "band"]  # fmt: skip
    assert covers("time-Transformers", "the time transformer") and not covers(
        "map", "bitmap"
    )


def test_intrinsic_lookup_prints_a_table(llm, tmp_path, monkeypatch):
    judged = lookup_mod.candidates
    monkeypatch.setattr(
        lookup_mod, "candidates", lambda step, sections: judged(step, sections)[:2]
    )  # fewer stub calls
    output = cli("intrinsic", "lookup", "--repeat", "1", "--out", tmp_path)
    assert "must recall (own anchors removed)" in output and "lookup: " in output
    assert "PASS" in output or "FAIL" in output

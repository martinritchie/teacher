from teacher.paper import Block
from teacher.spine import (
    MAX_WORDS,
    MOST_WORDS,
    MIN_WORDS,
    budget,
    check,
    pointed,
    Written,
)
from teacher.walk import Step, untrained


def step(name, anchors, phase="inference", details=()):
    return Step(id="", phase=phase, name=name, input="in", does="does", output="out", anchors=anchors, details=list(details))  # fmt: skip


POINT = "The exact sizes are in the paper's implementation details."


def test_the_sizes_pointer_is_kept_once_and_only_when_the_blocks_hold_sizes():
    text = f"Bands are split. {POINT} Each band is projected. {POINT}"
    assert pointed(text, [Block("p0.b0", "text", "We use 2, 4 and 12 bins.")]).count("exact sizes") == 1  # fmt: skip
    assert "exact sizes" not in pointed(text, [Block("p0.b0", "text", "The inverse STFT is applied.")])  # fmt: skip


def test_more_details_buy_more_words_up_to_a_cap():
    assert budget(step("a", [])) == (MIN_WORDS, MAX_WORDS)
    assert MAX_WORDS < budget(step("a", [], details=["x"] * 3))[1] <= budget(step("a", [], details=["x"] * 20))[1] == MOST_WORDS  # fmt: skip


def test_a_sentence_that_only_says_what_something_ensures_is_a_problem():
    w = Written(
        text="Bands differ. This step ensures the model works well.",
        data="bands",
        fact="split",
    )
    assert any("ensures" in p for p in check(w))


def test_a_gap_step_from_a_paragraph_a_training_step_cites_is_dropped():
    walked = [step("stft", ["p0.b1"]), step("mask", ["p0.b2"])]
    gap, cut = step("multi-resolution stft", ["p1.b5"]), step("enframe", ["p3.b6"])
    inference = [gap, cut, *walked]
    kept = untrained(
        inference,
        {id(s) for s in walked},
        [step("loss", ["p1.b3", "p1.b5"], "training")],
    )
    assert kept == [cut, *walked]

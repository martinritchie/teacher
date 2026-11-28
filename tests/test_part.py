"""A spoken chapter (part.py): three calls, the concept and why, the intuition and a naive implementation, each
checked for words TTS reads badly. The listener-and-checker loop is tested through `teacher narrate`."""

from teacher.testing import (
    PDF,
    block,
    component,
    run,
    spelled,
)


def test_each_part_gets_the_glossary_what_was_heard_and_the_previous_part(
    llm, tts, tmp_path
):
    """Every part uses the same names, knows what the listener heard, and continues from the last sentences."""
    llm.components = [component(1, [1]), component(2, [2])]
    run(PDF, "--out", tmp_path, "--no-audio")
    parts = llm.of("method")
    assert all("- the encoder (the paper's E): Encodes." in c.prompt for c in parts)
    assert all("Problem. Before. New." in block(c.prompt, "heard") for c in parts)
    assert block(parts[0].prompt, "previous") == ""
    for k, call in enumerate(parts[1:], start=1):
        assert (
            block(call.prompt, "previous")
            == f"Intuition {spelled(k)}. Implementation {spelled(k)}."
        )


def test_symbols_in_a_part_are_problems(llm, tts, tmp_path):
    """Numbers are spelled out in code, with no rewrite; words with symbols left in a part go to the rewrite as a
    problem, with or without the listener and checker."""
    llm.components = [component(1, [1])]
    llm.parts = ["Set K=4 for 99.9% accuracy."]
    run(PDF, "--out", tmp_path, "--no-audio")
    rewrite = llm.of("method")[1].prompt
    assert "K=four" in block(rewrite, "problems")
    assert "ninety-nine point nine percent" in block(rewrite, "draft")
    assert not llm.of("check")  # no listener or checker by default (part.CHECK_PARTS)


def test_a_part_with_one_step_or_no_example_has_no_intuition(llm, tts, tmp_path):
    """A standard one-step part, or one whose page gives no worked example, is the concept then the build."""
    one_step = component(1, [1]) | {"steps": ["Apply the inverse transform."]}
    llm.components = [
        one_step,
        component(2, [2]) | {"intuition": ""},
        component(3, [2]),
    ]
    llm.details = [one_step, component(2, [2]) | {"intuition": ""}, component(3, [2])]
    run(PDF, "--out", tmp_path, "--no-audio")
    assert len(llm.of("method")) == 3 and len(llm.of("intuition")) == 1


def test_analogies_and_filler_are_cut_in_code():
    from teacher.part import _clean

    text = "It rebuilds the wave. It is like weaving a tapestry. This is crucial. Imagine a pie. It outputs audio."
    assert _clean(text) == "It rebuilds the wave. It outputs audio."

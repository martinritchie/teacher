from types import SimpleNamespace

import teacher.servers as servers
from teacher.intrinsic.writer import yes
from teacher.paper import Block
from teacher.spine import (
    Note,
    Segment,
    Written,
    capped,
    clean,
    listed,
    numbers,
    check,
    short,
    write_step,
)
from teacher.tts import unspoken
from teacher.testing import SEGMENT, SMALL_MODEL, cli

STEP = SimpleNamespace(id="i2", name="transform", input="a waveform", does="An STFT.", output="a spectrogram", why="", key=["STFT"])  # fmt: skip


def test_note_grows_by_exactly_one(llm):
    model = servers.served(SMALL_MODEL, "")
    note = Note(data="a waveform", built=["The song is cut into segments."])
    seg = write_step(STEP, [Block("p0.b1", "text", "We apply an STFT.")], note, model)
    assert seg.step == "i2" and seg.note.built[:-1] == note.built
    assert len(seg.note.built) == 2 and len(llm.of("step writer")) == 1
    assert "Terms to use: STFT" in llm.of("step writer")[0].prompt


def test_number_and_list_checks_catch_size_chains():
    text = "The grid is two thousand forty-eight by ten by sixty-two."
    assert len(numbers(text)) == 3 and listed(text)
    found = check(Written(text=f"{text} {SEGMENT}", data="d", fact="f"))
    assert any("at most" in p for p in found) and any("sizes" in p for p in found)
    assert any("first sentence" in p for p in found)
    assert not check(Written(text=SEGMENT, data="d", fact="f"))


def test_yes_with_a_fake_quote_is_overruled(llm):
    model, llm.quote = (
        servers.served(SMALL_MODEL, ""),
        "The model uses a diffusion decoder.",
    )
    assert yes("Is there a decoder?", "The encoder maps tokens to vectors.", model)[0] is False  # fmt: skip
    llm.quote = "The encoder maps tokens to vectors."
    assert yes("Is there an encoder?", "The encoder maps tokens to vectors.", model)[0]


def test_writer_eval_prints_a_table(llm, tmp_path):
    out = cli("intrinsic", "writer", "--repeat", "1", "--out", tmp_path, "--server", "http://x")  # fmt: skip
    ok = {line.split("  ")[0]: line.split()[-1] for line in out.splitlines() if ")  " in line}  # fmt: skip
    assert len(ok) == 12 and ok["built grew by one (code)"] == "PASS" and ok["input said (coverage)"] == "PASS"  # fmt: skip
    assert (
        ok["no size lists (judge)"] == "FAIL"
    )  # the stub judge says yes to every question


LEAKY = ("We need the phase too. The model outputs a complex spectrogram X with shape C × T × F, where T is the number of frames. "
         "It takes the waveform with C channels and L samples, and a hop of 10 ms. The estimate Ŷ goes on. "
         "Imagine a cat, it is like a tapestry. The data now: a spectrogram. Built so far: - one fact.")  # fmt: skip


def test_clean_leaves_nothing_unspoken_and_no_note():
    text = clean(LEAKY)
    assert not unspoken(text) and "data now" not in text and "tapestry" not in text, (
        text
    )
    assert (
        "ten milliseconds" in text
        and " X" not in text
        and "Ŷ" not in text
        and "We need the phase too." in text
    )


def test_final_text_and_fact_are_capped_in_code():
    assert (
        capped("One step. It has two parts and three bins. Then four more. Done.")
        == "One step. It has two parts and three bins. Done."
    )
    assert (
        short(
            "The waveform becomes a complex spectrogram through a short window and a hop of ten milliseconds"
        )
        == "The waveform becomes a complex spectrogram through a short window."
    )
    assert any(
        "This" in p
        for p in check(
            Written(
                text=f"This is solved by a transform. {SEGMENT}", data="d", fact="f"
            )
        )
    )


def test_a_draft_with_problems_is_rewritten_first(llm):
    model, note = (
        servers.served(SMALL_MODEL, ""),
        Note(data="a waveform", built=["Cut."]),
    )
    draft = Segment(
        step="i2",
        text="Old text.",
        note=Note(data="a grid", built=["Cut.", "Old fact."]),
    )
    seg = write_step(
        STEP, [], note, model, ["The segment does not say what comes out."], draft
    )
    prompt = llm.of("step writer")[0].prompt
    assert (
        "Old text." in prompt
        and "does not say what comes out" in prompt
        and seg.note.built == ["Cut.", seg.note.built[-1]]
    )
    assert seg.note.built[-1] != "Old fact."

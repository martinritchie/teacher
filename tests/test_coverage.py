import json
from pathlib import Path
from types import SimpleNamespace

import teacher.servers as servers
import teacher.intrinsic.coverage as intrinsic_coverage
from teacher.coverage import KEY, _enough, missing, structure_problems
from teacher.paper import Block
from teacher.testing import SMALL_MODEL, cli

STEP = SimpleNamespace(id="i2", input="a waveform", does="An STFT.", output="a spectrogram", key=["STFT"])  # fmt: skip
TEXT = (
    "A waveform goes in. The short-time Fourier transform turns it into a spectrogram."
)


def test_a_yes_whose_quote_is_not_in_the_text_is_missing(llm):
    model = servers.served(SMALL_MODEL, "")
    assert (
        missing(STEP, TEXT, model, votes=1) == []
    )  # the stub quotes the segment's first line
    llm.quote = "A spectrogram of the drums comes out."
    assert missing(STEP, TEXT, model, votes=1) == [
        "The segment does not say what goes in: a waveform",
        "The segment does not say what the step does: An STFT.",
        "The segment does not say what comes out: a spectrogram",
        "The segment does not mention the key term: STFT",
    ]


def test_a_yes_quote_needs_three_words_or_a_word_of_a_short_key():
    assert _enough("the short window", "What the step does: x") and not _enough("the band", "What the step does: x")  # fmt: skip
    assert _enough("subband", f"{KEY}subbands") and not _enough("pieces", f"{KEY}subbands")  # fmt: skip


def test_structure_problems():
    steps = [SimpleNamespace(id="i1"), SimpleNamespace(id="i2")]
    segs = [SimpleNamespace(step="i1", text='As [p0.b1] and [p9.b9] say, "our model takes a segment of 8-seconds waveform".'),  # fmt: skip
            SimpleNamespace(step="i7", text='It "splits the song into many small overlapping pieces".')]  # fmt: skip
    source = "Our model takes a segment of 8-seconds waveform for input."
    found = structure_problems(steps, segs, {"i1": [Block("p0.b1", "text", source)]}, source)  # fmt: skip
    assert found == [
        "Step i2 has no segment.",
        "A segment is for an unknown step: i7",
        "Segment i1 cites an anchor that is not in the paper: p9.b9",
        'Segment i7 quotes words that are not in the paper: "splits the song into many small overlapping pieces"',
    ]


def test_coverage_eval_prints_a_table(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(intrinsic_coverage, "VOTES", 1)
    gold = Path("evals/gold/bs-roformer")  # two steps of it, to keep the stub calls few
    for name in ("structure.json", "paper.md"):
        (tmp_path / name).write_text((gold / name).read_text())
    walk, script = (
        json.loads((gold / f"{n}.json").read_text()) for n in ("walk", "script")
    )
    (tmp_path / "walk.json").write_text(
        json.dumps(
            {
                "inference": [s | {"key": s["key"][:1]} for s in walk["inference"][:2]],
                "training": [],
            }
        )
    )
    (tmp_path / "script.json").write_text(json.dumps(script[:2]))
    out = cli("intrinsic", "coverage", "--gold", tmp_path, "--repeat", "1", "--out", tmp_path, "--server", "http://x")  # fmt: skip
    ok = {line[:40].strip(): line.split()[-1] for line in out.splitlines() if line.endswith(("PASS", "FAIL")) and ":" not in line}  # fmt: skip
    assert ok == {"false-flag rate, complete segments": "PASS", "catch rate, removed keys": "FAIL",
                  "catch rate, removed steps": "FAIL", "structure catches dropped segment": "PASS"}  # fmt: skip

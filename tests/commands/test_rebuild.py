"""`teacher rebuild` (commands/rebuild.py): the listener rebuilds the steps from the method chapters only, and the walk matcher scores them against the gold."""

import json

from typer.testing import CliRunner

from teacher.cli import app

GOLD = {"inference": [{"id": "i1", "name": "short-time Fourier transform", "input": "a waveform", "does": "STFT.", "output": "a spectrogram"},
                      {"id": "i2", "name": "band split", "input": "a spectrogram", "does": "Cuts bands.", "output": "bands"},
                      {"id": "i3", "name": "mask estimation", "input": "bands", "does": "Estimates masks.", "output": "masks"}],
        "training": [{"id": "t1", "name": "L1 loss on waveform and spectrogram", "input": "y", "does": "Compares.", "output": "a loss"}]}  # fmt: skip


def test_rebuild_scores_each_script_against_the_gold_walk(llm, tmp_path):
    """Two of three inference steps are named alike (no call); the training step goes to the matcher. Rows are grouped by folder."""
    (tmp_path / "gold").mkdir()
    (tmp_path / "gold/walk.json").write_text(json.dumps(GOLD))
    (tmp_path / "old").mkdir()
    script = tmp_path / "old/2309.02612.md"
    script.write_text("# Episode\n\n## Contributions\n\nWhat is new.\n\n## Method\n\nThe STFT comes first.\n")  # fmt: skip
    result = CliRunner().invoke(app, [str(a) for a in ("rebuild", script, "--gold", tmp_path / "gold", "--repeat", "2", "--server", "http://x", "--out", tmp_path / "out")])  # fmt: skip
    assert result.exit_code == 0, result.output
    print(output := result.output)
    rebuilds = llm.of("rebuild")
    assert len(rebuilds) == 2 and "The STFT comes first." in rebuilds[0].prompt
    assert "What is new." not in rebuilds[0].prompt and len(llm.of("step match")) == 4
    assert "old/2309.02612" in output and "0.67 ± 0.00" in output and "3.00 ± 0.00" in output  # fmt: skip
    report = next((tmp_path / "out").glob("*[0-9].md")).read_text()
    assert "| t1 L1 loss on waveform and spectrogram | t1 the loss |" in report and "| i3 mask estimation | - |" in report  # fmt: skip

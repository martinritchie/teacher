"""The data walk (walk.py) and its intrinsic eval (intrinsic/walk.py)."""

import re

import teacher.walk as walk_mod
from teacher.intrinsic.walk import one_to_one, order
from teacher.paper import Block, Section
import teacher.servers as servers
from teacher.settings import SCRIPT_MODEL
from teacher.testing import cli

SECTIONS = [Section("2", "Method", [Block(f"p0.b{k}", "text", f"Paragraph {k}.") for k in range(3)])]  # fmt: skip


def test_steps_are_numbered_by_phase_with_unknown_anchors_and_repeats_dropped(llm):
    """Inference first (i1..), then training (t1..). The one paragraph no inference step cites holds a missing step, put first; "the mask" is refined into
    two (an unknown anchor gives the step's own; the next block is shown). An anchor not in the sections, a repeated name and a training
    step whose plain name is close to an inference step's ("The_Transform-ins") are dropped, and the training call
    is told the inference steps."""
    walked = walk_mod.steps(SECTIONS, servers.served(SCRIPT_MODEL, ""))
    assert [(s.id, s.phase, s.name, s.anchors) for s in walked] == [
        ("i1", "inference", "the chunking", ["p0.b2"]),
        ("i2", "inference", "the transform in", ["p0.b0"]),
        ("i3", "inference", "the mask estimate", ["p0.b1"]),
        ("i4", "inference", "the mask multiply", ["p0.b2"]),
        ("t1", "training", "the loss", ["p0.b1"]),
    ]
    assert (
        len(llm.of("refine")) == 4 and len(llm.of("gap")) == len(llm.of("place")) == 1
    )
    assert "- the mask" in llm.of("training walk")[0].prompt and len(llm.of("tag")) == 1


def test_a_gap_step_put_first_that_does_not_act_on_the_raw_input_is_dropped(llm):
    llm.first = False
    walked = walk_mod.steps(SECTIONS, servers.served(SCRIPT_MODEL, ""))
    assert "the chunking" not in [s.name for s in walked] and len(llm.of("first")) == 1


def test_one_call_lists_both_phases_without_split(llm, monkeypatch):
    monkeypatch.setattr(walk_mod, "SPLIT", False)
    walked = walk_mod.steps(SECTIONS, servers.served(SCRIPT_MODEL, ""), tagged=True)
    assert [(s.id, s.name) for s in walked] == [("i1", "the chunking"), ("i2", "the transform in"), ("t1", "the loss")]  # fmt: skip
    assert len(llm.of("data walk")) == 1 and not llm.of("tag")


def test_matching_is_one_to_one_in_gold_order_and_order_counts_increasing_pairs():
    assert one_to_one(["i1", "none", "i1", "i2", "t1"]) == (["i1", None, None, "i2", "t1"], 1)  # fmt: skip
    assert order([[0, None, 2, 1], [5, 6]]) == 2 / 3 and order([[0], []]) == 1.0


def test_intrinsic_walk_prints_a_table(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "teacher.intrinsic.walk.keep", lambda sections, llm: sections
    )  # no tag calls: faster
    out = cli("intrinsic", "walk", "--repeat", "1", "--out", tmp_path)
    assert re.search(r"recall \(required inference\).*(PASS|FAIL)", out)
    assert "walk: FAIL" in out and "merged" in out


def test_a_training_step_repeats_an_inference_step_only_if_it_also_shares_an_anchor():
    def step(name, phase, anchors):
        return walk_mod.Step(id="", phase=phase, name=name, input="x", does="d", output="y", anchors=anchors)  # fmt: skip

    inference = [step("multi-resolution STFTs", "inference", ["p0.b1"]), step("band split", "inference", ["p0.b2"])]  # fmt: skip
    walked = walk_mod._unique([step("multi_resolution MAE loss", "training", ["p0.b9"]), step("Band-Splits", "training", ["p0.b2"])], inference)  # fmt: skip
    assert [s.name for s in walked] == ["multi_resolution MAE loss"]


def test_sources_are_whole_blocks_under_the_budget_and_training_ranks_its_sections(monkeypatch):  # fmt: skip
    monkeypatch.setattr(walk_mod, "MAX_WALK_TOKENS", 12)  # 42 characters: one block
    sections = [Section("1", "Intro", [Block("p0.b0", "text", "Some background here.")]),
                Section("2", "Training", [Block("p0.b1", "text", "The loss and the training data.")])]  # fmt: skip
    assert walk_mod._sources(sections) == "## 1 Intro\n\n[p0.b0] Some background here."
    assert walk_mod._sources(sections, training=True) == "## 2 Training\n\n[p0.b1] The loss and the training data."  # fmt: skip


def test_a_missing_loss_is_found_and_put_before_the_weight_update(llm):
    def step(name):
        return walk_mod.Step(id="", phase="training", name=name, input="x", does="d", output="y", anchors=["p0.b0"])  # fmt: skip

    model = servers.served(SCRIPT_MODEL, "")
    assert [s.name for s in walk_mod.loss([step("make examples"), step("EMA of the weights")], SECTIONS, model)] == ["make examples", "the objective", "EMA of the weights"]  # fmt: skip
    assert [s.name for s in walk_mod.loss([step("the loss")], SECTIONS, model)] == ["the loss"]  # fmt: skip
    assert len(llm.of("has loss")) == 2 and len(llm.of("loss")) == 1

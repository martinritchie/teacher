"""`teacher parse-eval` (commands/parse_eval.py): parses of the papers scored against their golden files, evals/<paper>-truth.md."""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from teacher.cli import app
from teacher.commands.parse_eval import (
    EVALS,
    PAPERS,
    differences,
    formulas,
    mistakes,
    reformatted,
    table_scores,
    teds,
    text_distance,
)
from teacher.testing import PDF_MARKDOWN


def test_the_truth_has_no_mistakes_and_minerus_saved_parse_has_its_known_ones(tmp_path):
    """Scoring the truth gives 0; tests/data/calm.md (MinerU's parse) keeps the 150 mistakes found against the LaTeX."""
    (tmp_path / "truth.md").write_text((EVALS / "calm-truth.md").read_text())
    for path, count in ((tmp_path / "truth.md", 0), (PDF_MARKDOWN, 150)):
        result = CliRunner().invoke(app, ["parse-eval", "--paper", "calm", "--markdown", str(path), "--no-judge", "--out", str(tmp_path)])  # fmt: skip
        assert (
            result.exit_code == 0
            and f"({count} tokens;" in result.output.splitlines()[-1]
        )


@pytest.mark.parametrize(
    "truth, parsed, wrong",
    [
        (
            r"so $K = 4$ and $\beta$",
            "so K = 4 and β",
            0,
        ),  # a lone symbol or plain arithmetic may be text
        (
            r"$$\mathbb{E}_{x}[f] \le 1\tag{3}$$",
            r"$$\mathbb {E} _ {x} [ f ] \leq 1$$",
            0,
        ),  # spacing, synonyms, tags
        (
            r"$\mathbf{z}_i$ is",
            r"$\mathbf{Z}_i$ is",
            1,
        ),  # a wrong letter is a wrong span
        ("a large-magnitude value", "a largemagnitude value", 2),  # a merged word
        (
            "| a | b |\n| --- | --- |\n| ✓ |  |",
            "| a | b |\n| --- | --- |\n|  | ✓ |",
            2,
        ),  # a tick in the wrong column
    ],
)
def test_what_counts_as_a_mistake(truth, parsed, wrong):
    assert sum(max(len(a), len(b)) for a, b in mistakes(truth, parsed)) == wrong


def test_the_judge_rules_on_each_difference_and_only_changes_in_meaning_count(
    llm, tmp_path
):
    """One judge call per difference that is more than formatting (the joined word is settled in code); the headline counts those it calls changed (the stub: any with maths on either side)."""
    truth = "## 1 INTRO\n\nWe set $\\mathbf{z}_i$ to a large-magnitude value.\n\n## 2 MORE\n\nThen $T = 1/n$ holds.\n"
    parsed = (
        truth.replace("mathbf{z}", "mathbf{Z}")
        .replace("large-magnitude", "largemagnitude")
        .replace("$T", "$\\bar{T}")
    )
    (tmp_path / "parsed.md").write_text(parsed)
    with patch("teacher.commands.parse_eval.EVALS", tmp_path):
        (tmp_path / "calm-truth.md").write_text(truth)
        result = CliRunner().invoke(app, ["parse-eval", "--paper", "calm", "--markdown", str(tmp_path / "parsed.md"), "--out", str(tmp_path)])  # fmt: skip
    assert result.exit_code == 0 and len(llm.of("parse")) == 2
    assert result.output.splitlines()[-1].startswith(
        "2 meaning-changing mistakes in 3 differences"
    )
    assert "1 " in next(
        r for r in result.output.splitlines() if r.startswith("2 ")
    )  # section 2: one, changed


@pytest.mark.parametrize(
    "paper, parse, same",
    [
        (["hidden_size"], ["hidden", "size"], True),  # a word split
        (
            [r"math:P_accept(x)=P(x)^{1/T}"],
            ["p_accept", "x", r"math:P(x)^{1/T}"],
            True,
        ),  # maths moved into text
        (
            [r"math:\mathbf{z}_i"],
            [r"math:\mathbf{Z}_i"],
            False,
        ),  # case matters in maths
        (
            [r"math:\boldsymbol{\sigma}"],
            [r"math:\sigma"],
            True,
        ),  # a font change is formatting
        ([r"math:\alpha\in(0,2)"], ["α", "∈", "0", "2"], True),  # maths as Unicode text
        (
            [r"math:P(x)^{1/T}"],
            ["p", "x", "1", "t"],
            False,
        ),  # a lost superscript is not
        ([], ["17"], True),  # a page or line number
        (["cell:✓"], [], False),  # a lost tick
    ],
)
def test_formatting_only_differences_are_settled_without_the_judge(paper, parse, same):
    assert reformatted({"paper": paper, "parse": parse}) is same


@pytest.mark.parametrize("paper", PAPERS)
def test_every_golden_file_scores_perfectly_against_itself(paper):
    truth = (EVALS / f"{paper}-truth.md").read_text()
    edits, _ = text_distance(truth, truth)
    right, total = formulas(truth, differences(truth, truth))
    assert edits == 0 and right == total > 0
    assert all(s == (1.0, 1.0) for s in table_scores(truth, truth))


def test_markdown_scores_one_paper_and_unknown_papers_are_refused(tmp_path):
    (tmp_path / "parsed.md").write_text("text")
    for args in (["--markdown", str(tmp_path / "parsed.md")], ["--paper", "nope"]):
        assert (
            CliRunner()
            .invoke(app, ["parse-eval", *args, "--no-judge", "--out", str(tmp_path)])
            .exit_code
            != 0
        )


def test_text_edit_distance_counts_characters_and_leaves_out_formulas():
    truth = "## 1 A\n\nthe cat sat on $\\frac{a}{b}$ the mat\n"
    parsed = truth.replace("cat", "dog").replace("frac", "dfrac")
    assert text_distance(truth, parsed) == (3, len("1 a the cat sat on the mat"))


def test_a_formula_is_wrong_only_when_more_than_its_formatting_changes():
    truth = "## 1 A\n\nso $P(x)^{1/T}$ and $\\mathbf{z}_i$ hold\n"
    parsed = "## 1 A\n\nso $P(x)^{1/T}$ and $\\mathbf{Z}_i$ hold\n"
    assert formulas(truth, differences(truth, parsed)) == (1, 2)


def test_teds_matches_tables_in_either_format_and_scores_a_lost_one_zero():
    html = "<table><tr><td>a</td><td>b</td></tr><tr><td>1</td><td>2</td></tr></table>"
    markdown = "| a | b |\n| --- | --- |\n| 1 | 2 |\n"
    assert table_scores(html + "\n\n" + html, markdown) == [(1.0, 1.0), (0.0, 0.0)]


def test_teds_charges_misplaced_cells_but_teds_s_only_structure():
    a = [[("x", 1, 1), ("y", 1, 1)], [("1", 1, 1), ("2", 1, 1)]]
    swapped = [[("x", 1, 1), ("y", 1, 1)], [("2", 1, 1), ("1", 1, 1)]]
    merged = [[("x", 2, 1)], [("1", 1, 1), ("2", 1, 1)]]
    assert teds(a, swapped) == 1 - 2 / 7 and teds(a, swapped, structure=True) == 1.0
    assert teds(a, merged, structure=True) < 1.0


def test_each_papers_result_is_appended_to_the_eval_log(tmp_path):
    import json

    import teacher.results as results

    results.LOG.write_text('{"earlier": 1}\n')
    for _ in range(2):
        CliRunner().invoke(app, ["parse-eval", "--paper", "bs-roformer", "--markdown", str(EVALS / "bs-roformer-truth.md"), "--no-judge", "--out", str(tmp_path)])  # fmt: skip
    lines = [json.loads(line) for line in results.LOG.read_text().splitlines()]
    assert lines[0] == {"earlier": 1} and len(lines) == 3
    assert (
        lines[-1]["eval"] == "parse-eval"
        and lines[-1]["paper"] == "bs-roformer"
        and lines[-1]["changed"] == 0
    )
    assert (
        lines[-1]["parser"] == "bs-roformer-truth.md"
        and lines[-1]["teds"] == 1.0
        and lines[-1]["commit"]
    )

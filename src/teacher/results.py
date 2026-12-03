"""The eval log, evals/log.jsonl: one JSON line per result, appended by every eval run and never rewritten, so
results can be compared across branches and over time. Git merges it as a union (.gitattributes), so lines
appended on two branches are both kept."""

import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).parents[2]
LOG = REPO / "evals/log.jsonl"


def log_result(eval: str, **fields) -> None:
    """Append one result, stamped with the time, branch and commit (and whether the tree had uncommitted changes)."""
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731  # fmt: skip
    stamp = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "eval": eval, "branch": git("branch", "--show-current"),
             "commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}  # fmt: skip
    with LOG.open("a") as f:
        f.write(json.dumps(stamp | fields) + "\n")

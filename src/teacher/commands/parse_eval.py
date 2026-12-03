"""`teacher parse-eval`: read each paper's PDF with MinerU (on the GPU) and count the places it changes what the paper
says, against its golden file evals/<paper>-truth.md: a token diff, section by section, finds every difference, and
the judge rules on each. Also the standard measures: text edit distance, formula accuracy, and TEDS for tables."""

import difflib
import html
import re
import time
import unicodedata
from pathlib import Path

import typer
from pydantic import BaseModel, Field

from teacher.llm import agent, ask, parallel, start_trace
from teacher.servers import serve_script_model
from teacher.settings import JUDGE_MODEL

ROOT = Path(__file__).parents[3]
EVALS = (
    ROOT / "evals"
)  # <paper>-truth.md: MinerU's parse with every error found against the paper's LaTeX corrected
PAPERS = {
    "calm": "CALM*",
    "i-jepa": "JEPA*",
    "bs-roformer": "BS-RoFormer*",
}  # name: folder under papers/ with its PDF
SAME = {"leq": "le", "geq": "ge", "bm": "boldsymbol", "pmb": "boldsymbol", "ldots": "dots", "cdots": "dots", "rightarrow": "to", "gets": "leftarrow", "text": "mathrm", "textrm": "mathrm", "operatorname": "mathrm", "lvert": "|", "rvert": "|", "lVert": "|", "rVert": "|", "left": "", "right": "", "displaystyle": "", "quad": "", "qquad": ""}  # fmt: skip


def math(tex: str) -> list[str]:
    """One maths span, spelled one way: no spaces, tags, labels or alignment, synonyms, upright text and needless
    braces unified, and punctuation at its edges dropped. A lone symbol ($K$, $\\beta$, $\\mathbf{z}$) or plain
    arithmetic ($K=4$) comes back as words, so writing it as text is not a mistake."""
    tex = (
        html.unescape(tex)
        .replace("$", "")
        .replace(r"\%", "%")
        .replace(r"\begin{cases}", r"\{")
    )
    tex = re.sub(r"\\(tag|label)\{[^}]*\}|\\(begin|end)\{\w+\}(\s*\{[\w| ]*\})?|&|(?<!\\)\\[ ,;!]", "", tex)  # fmt: skip
    tex = re.sub(
        r"\\(mathbb|mathbf|mathcal|boldsymbol|bm|tilde|bar|hat|dot)\s+(\w)",
        r"\\\1{\2}",
        tex,
    )
    tex = re.sub(r"\\([a-zA-Z]+)", lambda m: "\\" + SAME[m[1]] if SAME.get(m[1]) else "" if m[1] in SAME else m[0], tex)  # fmt: skip
    tex = re.sub(r"\s+", "", tex)
    tex = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", tex)
    tex = (
        tex.replace(r"\|", "||")
        .replace("''", r"^{\prime\prime}")
        .replace("'", r"^{\prime}")
    )
    tex = re.sub(r"(?<![A-Za-z\\])\{(\\?[A-Za-z0-9*]+)\}", r"\1", tex).strip(".,;:")
    tex = re.sub(r"\{(\\\{[^{}]*\\\})\}", r"\1", tex)
    if tex.count("(") != tex.count(")"):
        tex = tex.removeprefix("(") if tex.startswith("(") else tex.removesuffix(")")
    if (
        re.fullmatch(r"\(([^()]*)\)", tex) and "," not in tex
    ):  # ($N \gg n$) is $N \gg n$; an interval keeps its brackets
        tex = tex[1:-1]
    if lone := re.fullmatch(
        r"(?:\\(?:mathbf|boldsymbol|mathcal|mathit)\{)?(\\?[A-Za-z]+)\}?", tex
    ):
        name = lone[1].lstrip("\\")
        try:
            return [unicodedata.lookup(f"GREEK SMALL LETTER {name.removeprefix('var').upper()}")]  # fmt: skip
        except KeyError:
            return [name.lower()]
    if re.fullmatch(r"[\w=+\-.,()<>/%|]*", tex):
        return re.findall(r"\w+", tex.lower())
    return [f"math:{tex}"]


def tokens(md: str) -> list[str]:
    """Words (lowercase), maths spans (`$…$`, `$$…$$`, `\\(…\\)`) and table cells, in reading order; references dropped."""
    md = re.sub(
        r"(?msi)^#+ \W*(?:\d+\.?\s*)?references\b.*?(?=^#+ |\Z)",
        "",
        unicodedata.normalize("NFKC", md),
    )
    md = re.sub(r"(?<!\$)\$\s*([,;])\s*\$(?!\$)", r"\1 ", md)  # $a$, $b$ is $a, b$
    md = re.sub(
        r"</?(?!t[dh]\b)[a-zA-Z][^<>$]*>", " ", md
    )  # tags, but not a table cell's
    out = []
    for m in re.finditer(r"<t[dh][^>]*>(?P<cell>.*?)</t[dh]>|\$\$(?P<display>.+?)\$\$|\$(?P<inline>.+?)\$|\\\((?P<paren>.+?)\\\)|^\|(?P<row>[^\n]*)\|$|(?P<text>[^$<|\\]+|.)", md, re.S | re.M):  # fmt: skip
        kind, value = next((k, v) for k, v in m.groupdict().items() if v is not None)
        if kind == "row":
            out += (
                [] if set(value) <= set("-| ") else [cell(c) for c in value.split("|")]
            )
        elif kind == "cell":
            out.append(cell(value))
        elif kind == "text":
            words = re.findall(r"\w+|[^\w\s\x00-\x7f]", re.sub(r"<[^>]+>", " ", html.unescape(value)).lower())  # fmt: skip
            out += [
                w.strip("_")
                for w in words
                if w.strip("_")
                and (w[0].isalnum() or w[0] == "_" or unicodedata.category(w)[0] == "S")
            ]  # _italics_; ∈ ≤ ✓ kept
        else:
            out += math(value)
    return out


def cell(text: str) -> str:
    """A table cell as one token, its words and maths normalised like the body's."""
    text = re.sub(r"<[^>]+>", " ", text)
    return "cell:" + (
        " ".join(tokens(text)) or "".join(text.split())
    )  # a cell of symbols (✓) keeps them


class Judged(BaseModel):
    why: str = Field(
        description="One sentence: what differs, and whether it changes the meaning."
    )
    changed: bool = Field(description="True if a reader of the parse would take away something different from the paper.")  # fmt: skip


_judge = agent("judge/parse", Judged, thinks=True)


def sections(md: str) -> dict[str, str]:
    """Each heading with the text under it, keyed by its number (3.3.2, A.1) or, without one, its first four words.
    The references are left out, numbered ("6. REFERENCES") or not."""
    parts = re.split(r"(?m)^#+ (.*)$", md)
    out = {"": parts[0]}
    for head, body in zip(parts[1::2], parts[2::2]):
        if re.match(r"\W*(?:\d+\.?\s*)?references\b", head, re.I):
            continue
        number = re.match(
            r"((?:\d+|[A-Z])(?:\.\d+)*)\.?\s", head
        )  # "3.2 Title" or "3.2. Title"
        key = number[1] if number else " ".join(re.findall(r"\w+", head.lower())[:4])
        out[key] = out.get(key, "") + head + "\n" + body
    return out


def differences(truth: str, parsed: str) -> list[dict]:
    """Each place the parse differs from the truth, section by section (matched by heading), with 15 tokens of
    the truth either side."""
    t, p = sections(truth), sections(parsed)
    keys = [k for k in [*t, *(k for k in p if k not in t)] if k != "references"]
    return [
        d for k in keys for d in _diff(k, tokens(t.get(k, "")), tokens(p.get(k, "")))
    ]


def _diff(key: str, a: list[str], b: list[str], moves: bool = True) -> list[dict]:
    """A block of 10+ tokens the parse put elsewhere in its section shows as left out here and added there:
    such a pair is compared with itself instead, so a move is not two mistakes."""
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    out = [{"section": key, "paper": a[i1:i2], "parse": b[j1:j2], "before": a[max(0, i1 - 15) : i1], "after": a[i2 : i2 + 15]} for op, i1, i2, j1, j2 in ops if op != "equal"]  # fmt: skip
    for d in [d for d in out if moves and len(d["paper"]) >= 10 and not d["parse"]]:
        similar = lambda e: difflib.SequenceMatcher(None, d["paper"], e["parse"], autojunk=False).ratio() > 0.6  # noqa: E731  # fmt: skip
        if e := next((e for e in out if len(e["parse"]) >= 10 and not e["paper"] and similar(e)), None):  # fmt: skip
            out.remove(e)
            i = out.index(d)
            out[i : i + 1] = _diff(key, d["paper"], e["parse"], moves=False)
    return out


def mistakes(truth: str, parsed: str) -> list[tuple[list[str], list[str]]]:
    """Each place the parse differs from the truth: (what the truth has, what the parse has)."""
    return [(d["paper"], d["parse"]) for d in differences(truth, parsed)]


SYMBOLS = {"∈": "in", "≤": "le", "≥": "ge", "∑": "sum", "∏": "prod", "∼": "sim", "≈": "approx", "←": "leftarrow", "→": "to", "∞": "infty", "·": "cdot", "×": "times", "±": "pm", "∝": "propto", "≫": "gg", "∅": "emptyset", "ℝ": "R", "−": "", "∗": "", "▷": "triangleright"}  # fmt: skip


def _chars(ts: list[str]) -> str:
    """The letters, digits and symbols of some tokens, without font commands, accents or the LaTeX/Unicode
    split: `\\mathbf{z}_i` and "z i", `\\alpha\\in` and "α ∈" give the same."""
    s = "".join(t.removeprefix("math:").removeprefix("cell:") for t in ts).replace(
        "\\var", "\\"
    )
    s = re.sub(
        r"\\(mathbf|boldsymbol|bm|pmb|mathcal|mathbb|mathrm|mathit|text)\b", "", s
    )
    greek = lambda c: unicodedata.name(c, "").split()[-1].lower() if unicodedata.name(c, "").startswith("GREEK") else c  # noqa: E731  # fmt: skip
    s = "".join(SYMBOLS.get(c, greek(c)) for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))  # fmt: skip
    return "".join(re.findall(r"[^\W_]|[^\x00-\x7f]", s))


def _structure(ts: list[str]) -> int:
    """Superscripts, fractions, roots and binomials: what maths written as text loses, P(x)^{1/T} as P(x)1/T."""
    s = "".join(ts)
    return s.count("^") - len(re.findall(r"\^(\*|\\prime)", s)) + len(re.findall(r"\\(frac|sqrt|binom)", s)) + sum(unicodedata.decomposition(c).startswith("<super>") for c in s)  # fmt: skip


def reformatted(d: dict) -> bool:
    """True if only the formatting differs: both sides have the same letters, digits and symbols once spacing,
    `$`, `_`, hyphens, brackets, fonts and accents are ignored (a word split or joined, maths written as text),
    with case ignored too when text moved into or out of maths, since words are lowercase. Not when a
    superscript or fraction is lost. A number the parse adds that the paper's side lacks is a page or algorithm line number."""
    if not d["paper"] and len(d["parse"]) == 1 and d["parse"][0].isdigit():
        return True
    if _structure(d["paper"]) != _structure(d["parse"]):
        return False
    moved = any(not t.startswith(("math:", "cell:")) for t in d["paper"] + d["parse"])
    a = _chars(d["paper"])
    b = _chars(
        [t for t in d["parse"] if not (t.isdigit() and t not in a)]
    )  # line numbers
    return a.lower() == b.lower() if moved else a == b


def shown(tokens: list[str]) -> str:
    return " ".join(f"${t[5:]}$" if t.startswith("math:") else f"[{t[5:]}]" if t.startswith("cell:") else t for t in tokens)  # fmt: skip


def text_distance(truth: str, parsed: str) -> tuple[int, int]:
    """Word-level edit distance over the text, formulas and table cells left out, section by section: (edits, the
    longer side's words). Their ratio is the normalised edit distance that OmniDocBench and Nougat report."""
    t, p = sections(truth), sections(parsed)
    words = lambda md: [w for w in tokens(md) if not w.startswith(("math:", "cell:"))]  # noqa: E731
    edits = size = 0
    for k in dict.fromkeys([*t, *p]):
        a, b = words(t.get(k, "")), words(p.get(k, ""))
        ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        edits += sum(
            max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in ops if op != "equal"
        )
        size += max(len(a), len(b))
    return edits, size


def formulas(truth: str, diffs: list[dict]) -> tuple[int, int]:
    """(formulas read right, formulas in the truth): a formula is right unless a difference that is more than
    formatting touches it; exact match after normalisation, the simple stand-in for CDM."""
    total = sum(t.startswith("math:") for t in tokens(truth))
    return total - sum(
        t.startswith("math:") for d in diffs if not reformatted(d) for t in d["paper"]
    ), total


def tables(md: str) -> list[list[list[tuple[str, int, int]]]]:
    """Every table, HTML or Markdown, as rows of (normalised cell text, colspan, rowspan)."""
    import lxml.html

    span = lambda td, k: int(re.sub(r"\D", "", td.get(k) or "") or 1)  # noqa: E731
    found = []
    for m in re.finditer(
        r"(?s:<table.*?</table>)|(?m:(?:^\|[^\n]*\|[ \t]*(?:\n|\Z))+)", md
    ):
        if m[0].startswith("<"):
            rows = [[(cell(td.text_content()), span(td, "colspan"), span(td, "rowspan")) for td in tr.xpath("td|th")] for tr in lxml.html.fromstring(m[0]).iter("tr")]  # fmt: skip
        else:
            rows = [[(cell(c), 1, 1) for c in line.strip().strip("|").split("|")] for line in m[0].strip().splitlines() if not set(line) <= set("|-: \t")]  # fmt: skip
        found.append([r for r in rows if r])
    return found


def teds(a: list, b: list, structure: bool = False) -> float:
    """Tree Edit Distance Similarity (Zhong et al., 2020): 1 - tree edit distance / the larger tree's size, over
    table > row > cell trees, a cell renamed at the normalised edit distance of its text (TEDS-S: structure only)."""
    tree = lambda rows: ("table", "", [("tr", "", [(f"td{c}x{r}", text, []) for text, c, r in row]) for row in rows])  # noqa: E731  # fmt: skip

    def rename(x, y):
        if x[0] != y[0]:
            return 1.0
        return 0.0 if structure or not x[0].startswith("td") else _levenshtein(x[1], y[1]) / max(len(x[1]), len(y[1]), 1)  # fmt: skip

    ta, tb = tree(a), tree(b)
    return 1 - _tree_distance(ta, tb, rename) / max(_size(ta), _size(tb))


def _size(node) -> int:
    return 1 + sum(map(_size, node[2]))


def _tree_distance(a, b, rename) -> float:
    """Zhang-Shasha ordered tree edit distance; inserting or deleting a node costs 1."""

    def postorder(root):
        nodes, leftmost = [], []

        def walk(n):
            first = [walk(c) for c in n[2]]
            nodes.append(n)
            leftmost.append(first[0] if first else len(nodes) - 1)
            return leftmost[-1]

        walk(root)
        return nodes, leftmost

    (A, la), (B, lb) = postorder(a), postorder(b)
    keyroots = lambda left: sorted({x: i for i, x in enumerate(left)}.values())  # noqa: E731
    td = [[0.0] * len(B) for _ in A]
    for i in keyroots(la):
        for j in keyroots(lb):
            m, n, io, jo = i - la[i] + 2, j - lb[j] + 2, la[i] - 1, lb[j] - 1
            fd = [[0.0] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, n):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, m):
                for y in range(1, n):
                    if la[x + io] == la[i] and lb[y + jo] == lb[j]:
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[x - 1][y - 1] + rename(A[x + io], B[y + jo]))  # fmt: skip
                        td[x + io][y + jo] = fd[x][y]
                    else:
                        p, q = la[x + io] - 1 - io, lb[y + jo] - 1 - jo
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[p][q] + td[x + io][y + jo])  # fmt: skip
    return td[-1][-1]


def _levenshtein(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def table_scores(truth: str, parsed: str) -> list[tuple[float, float]]:
    """(TEDS, TEDS-S) for each table of the truth, against the parse's table that matches it best (each used once);
    a table the parse lost scores 0."""
    pool: list = tables(parsed)
    scores = []
    for t in tables(truth):
        best = max(
            ((teds(t, p), k) for k, p in enumerate(pool) if p is not None),
            default=(0.0, None),
        )
        scores.append(
            (best[0], teds(t, pool[best[1]], structure=True))
            if best[1] is not None
            else (0.0, 0.0)
        )
        if best[1] is not None:
            pool[best[1]] = None
    return scores


def parse_eval(
    paper: list[str] = typer.Option(
        None, help=f"Paper to score, repeatable: {', '.join(PAPERS)}; default all"
    ),
    markdown: Path = typer.Option(
        None,
        help="Score this Markdown instead of running MinerU on the PDF; needs one --paper",
    ),
    judge: bool = typer.Option(
        True, help="Ask the judge which differences change the meaning"
    ),
    server: str = typer.Option(
        None, help="URL of a running `teacher serve`; skips starting vLLM"
    ),
    show: int = typer.Option(40, help="How many meaning-changing mistakes to print"),
    out: Path = typer.Option(Path("out/parse-eval"), help="Output directory"),
):
    """Count the places a parse of each paper changes what it says: the token diff against evals/<paper>-truth.md
    finds every difference, section by section, and the judge rules on each one. Also reports normalised text edit
    distance, formulas read exactly, and TEDS / TEDS-S per table."""
    from teacher import source

    names = paper or list(PAPERS)
    if unknown := [n for n in names if n not in PAPERS]:
        raise typer.BadParameter(f"Unknown paper {unknown}: choose from {list(PAPERS)}")
    if markdown and len(names) != 1:
        raise typer.BadParameter("--markdown scores one paper: name it with --paper")
    pdf = lambda n: next((ROOT / "papers").glob(f"{PAPERS[n]}/*.pdf"))  # noqa: E731
    truths = {n: (EVALS / f"{n}-truth.md").read_text() for n in names}
    parsed = {n: markdown.read_text() if markdown else source._pdf_to_markdown(pdf(n).read_bytes()) for n in names}  # fmt: skip
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        (out / f"{stamp}.{n}.parsed.md").write_text(parsed[n])
    diffs = {n: differences(truths[n], parsed[n]) for n in names}
    if judge and any(diffs.values()):
        start_trace(out / f"{stamp}.trace.jsonl")
        fallback = Judged(why="The judge gave no valid reply.", changed=True)
        same = Judged(
            why="Only the formatting differs (checked in code).", changed=False
        )
        flat = [d for n in names for d in diffs[n]]
        with serve_script_model(JUDGE_MODEL, out / "judge-model.log", server) as llm:
            verdicts = iter(parallel(lambda d: same if reformatted(d) else ask(_judge, llm, fallback, paper=shown(d["paper"]), parse=shown(d["parse"]), before=shown(d["before"]), after=shown(d["after"])), flat))  # fmt: skip
            diffs = {n: [d | {"changed": v.changed, "why": v.why} for d in diffs[n] for v in [next(verdicts)]] for n in names}  # fmt: skip
    size = lambda ds: sum(max(len(d["paper"]), len(d["parse"])) for d in ds)  # noqa: E731
    changed = lambda ds: sum(d.get("changed", True) for d in ds)  # noqa: E731
    summary = [f"{'paper':12} {'diffs':>5} {'tokens':>6} {'changed':>7} {'/1k tok':>7} {'text NED':>8} {'formulas':>13} {'TEDS':>5} {'TEDS-S':>6}"]  # fmt: skip
    report, echo = [], []
    for n in names:
        ds, length = diffs[n], len(tokens(truths[n]))
        edits, words = text_distance(truths[n], parsed[n])
        right, total = formulas(truths[n], ds)
        tab = table_scores(truths[n], parsed[n])
        mean = lambda k: f"{sum(t[k] for t in tab) / len(tab):.3f}" if tab else "-"  # noqa: E731
        summary.append(f"{n[:12]:12} {len(ds):>5} {size(ds):>6} {changed(ds):>7} {1000 * changed(ds) / max(length, 1):>7.1f} {edits / max(words, 1):>8.4f} {f'{right}/{total}':>13} {mean(0):>5} {mean(1):>6}")  # fmt: skip
        rows = [f"{'section':12} {'differences':>11} {'tokens':>6} {'changed':>7}"]
        for key in dict.fromkeys(d["section"] for d in ds):
            sd = [d for d in ds if d["section"] == key]
            rows.append(f"{key[:12]:12} {len(sd):>11} {size(sd):>6} {changed(sd):>7}")
        echo += [f"\n{n}:", *rows]
        echo += [f"{n} {d['section']}: {d.get('why', '')}\n- {shown(d['paper'])[:150]}\n+ {shown(d['parse'])[:150]}\n" for d in [d for d in ds if d.get("changed", True)][:show]]  # fmt: skip
        tables_line = (
            "Tables (TEDS, TEDS-S): " + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in tab)
            if tab
            else "No tables."
        )
        report += [f"## {n}", "```\n" + "\n".join(rows) + "\n```", tables_line, *(f"- **{d['section']}** {'CHANGED' if d.get('changed', True) else 'same'}: {d.get('why', '')}\n  - paper: {shown(d['paper'])}\n  - parse: {shown(d['parse'])}" for d in ds)]  # fmt: skip
    judged = (
        f"judged by {JUDGE_MODEL}" if judge else "not judged: every difference counts"
    )
    every = [d for n in names for d in diffs[n]]
    last = f"{changed(every)} meaning-changing mistakes in {len(every)} differences ({size(every)} tokens; {judged})"
    legend = "changed per 1k truth tokens; text NED: word edits / words, formulas and tables left out; formulas: read exactly / all; TEDS, TEDS-S: mean over the truth's tables"  # fmt: skip
    (out / f"{stamp}.md").write_text(
        "\n\n".join(["```\n" + "\n".join(summary) + "\n```", legend, *report]) + "\n"
    )
    typer.echo(
        "\n".join([*echo, "", *summary, "", f"Details in {out / stamp}.md", last])
    )

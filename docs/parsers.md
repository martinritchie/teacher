# PDF parsers compared

Results of `teacher parse-eval` (see the README's [Parsing](../README.md#parsing-how-well-a-pdf-is-read) section for what each column measures). Every run is also a line in [`evals/log.jsonl`](../evals/log.jsonl); the numbers below are from commit `c8de839`, 3 December 2026, judged by the local Qwen3-14B. A rerun of the judge moves a paper's meaning-changing count by a few, so compare clear shifts.

| Paper | Parser | Meaning-changing (of differences) | Per 1k tokens | Text NED | Formulas exact | TEDS | TEDS-S |
|---|---|---|---|---|---|---|---|
| CALM | MinerU 4.2.3 (MinerU2.5 model) | 29 of 66 | 2.3 | 0.0050 | 214/233 | 0.888 | 0.898 |
| I-JEPA | MinerU 4.2.3 | 2 of 33 | 0.2 | 0.0010 | 36/36 | 0.997 | 0.997 |
| BS-RoFormer | MinerU 4.2.3 | 3 of 11 | 0.8 | 0.0003 | 41/44 | 0.999 | 1.000 |
| CALM | Nemotron 3.5 Parse, triple pass | 102 of 368 | 7.9 | 0.0568 | 132/233 | 0.988 | 0.994 |

## MinerU

The parser `teacher run` uses. Its mistakes are small and local:

- **CALM:** Table 2's ticks land in the wrong columns (hence TEDS 0.888), and inline maths slips: `\mathbf{Z}` for `\mathbf{z}`, invented accents (`\bar{T}`, `\dot{N}`, `\tilde{\mathcal{N}}`), dropped algorithm comments.
- **I-JEPA:** one row of MAE results put under data2vec in Table 1; otherwise only joined or split words.
- **BS-RoFormer:** three invented accents (`\hat{C}`, `\bar{B}`, `\bar{H}`).

About 20 seconds for CALM's 33 pages.

## Nemotron 3.5 Parse

Run with a triple pass and guarded merge, its blocks laid out like MinerU's (no page furniture or figures), on CALM only. Much worse on maths: it writes LaTeX on only 3 of the 33 pages, so most formulas come out as text that loses its structure (fractions, exponents, floors), or are left out; formulas 132/233 against MinerU's 214/233, and ten times the text edit distance. Better on tables: re-reading each table on its own gets CALM's Table 2 right, which MinerU doesn't (TEDS 0.988 against 0.888). About 193 seconds with plain Transformers (vLLM would be faster).

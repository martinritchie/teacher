# What teacher expects, stage by stage: a guide to the evals

This guide follows a paper through `teacher run`, in the order its stages run. At each stage it shows what the system is expected to get right and what checks that. Some checks run **inside the pipeline** on every run: they reject output or fix it in code. Others are **offline evals** that you run by hand while changing prompts: `teacher eval`, `teacher recall`, `teacher judge-bench` and `teacher audio-check`.

The data flow is in [`commands/run.py`](../src/teacher/commands/run.py#L25-L83): read → write the episode → make it speakable → speak.

## The map

| # | Stage | What is expected | Checked by | Kind |
|---|---|---|---|---|
| 1 | Read the source | Markdown without the references; typed blocks; the first page | functional test against `tests/data/calm.md`; **`teacher parse-eval`** (`evals/<paper>-truth.md`, three papers) | test; offline |
| 2 | Introduction | A paraphrase of the abstract, not a copy | `_copied` (8-word runs), `unspoken` | inline, one retry |
| 3 | Authors | Only names that are on the front page | name-on-page check | inline, one retry |
| 4 | Contributions | Spoken English, no symbols | `unspoken` | inline, one retry |
| 5a | Method plan from the wiki (PDFs) | Every method section covered, real anchors and links, reasons quoted from the source | `wiki.check` | inline, logged and repaired |
| 5b | Method plan from notes (blog posts) | Reasons quoted from the source | `_quoted` on `why_quote` | inline, reason dropped |
| 6 | Chapters | No symbols, at most 3 numbers, no analogies or filler, no repeated sentences | `_clean`, `_problems` | inline: cut in code, one retry |
| 7 | One node, narrated (outline tree) | States each listed fact; says nothing the source doesn't | **`teacher eval`** (`evals/cases.json`) | offline |
| 8 | The judge itself | Agrees with Claude's verdicts | **`teacher judge-bench`** (`evals/judge-reference.jsonl`) | offline |
| 9 | The whole episode | A listener keeps the shape of the method | **`teacher recall`** (`evals/recall.json`) | offline |
| 10 | Speech | Clips say the script, in one voice and one delivery | `make_speakable`; **`teacher audio-check`** | offline |

Two things the map shows:

- **`teacher eval` doesn't test what `teacher run` does now.** It narrates nodes of the *outline tree* through [`tree.narrate`](../src/teacher/tree.py#L90) → [`part.write_part`](../src/teacher/part.py#L120) (notes, then one writer call). `teacher run` writes chapters from the *wiki* through [`part.explain`](../src/teacher/part.py#L169) (concept → intuition → implementation). They share the symbol and number checks, the source and the judge, but not the writer prompts. `part/concept`, `part/intuition`, `part/implementation` and `episode/big_picture` are only measured end to end by `teacher recall`.
- **The opening chapters have no offline eval.** Introduction, authors and contributions are held only by their inline checks.

---

## How inline checks work: `ask_until`

Most in-pipeline checks use one loop, [`llm.ask_until`](../src/teacher/llm.py#L103-L118):

1. Ask the agent. Apply `clean` (fixes code can make, such as spelling out numbers).
2. Run `check(output)`. If it returns problems and tries remain, ask again with the last output as `<draft>` and the problems as `<problems>` (rendered by [`_shared/problems.md`](../src/teacher/prompts/_shared/problems.md)).
3. **The last try is never checked**, so it is kept whatever it says. The default is `tries=2`, which means one rewrite.

So an inline check sets what the system should produce, but it can't guarantee it. After the one retry, the output is used as it is. To see when a check fired, look for repeated calls to the same agent in `out/run/<name>.trace.jsonl`.

---

## 1. Read the source

[`source.read_source`](../src/teacher/source.py#L24) turns a path or URL into a `Paper`: Markdown from MinerU (or trafilatura for HTML), cut at the references ([`_cut_references`](../src/teacher/source.py#L122)). It also keeps MinerU's typed blocks (`structure`) and the first page's text layer from pdfium ([`_first_page`](../src/teacher/source.py#L46)), which keeps footnotes that MinerU drops. [`paper.from_mineru`](../src/teacher/paper.py#L52) builds the section tree from heading numbers, gives every block an anchor such as `p2.b7`, and stops at a References heading.

**Expected:** MinerU still reads the CALM PDF into the same headings. **Checked by:** a functional test (`make test-functional`) against [`tests/data/calm.md`](../tests/data/calm.md). The unit-test spec is [`tests/test_source.py`](../tests/test_source.py) and [`tests/test_paper.py`](../tests/test_paper.py).

**How well it reads:** `teacher parse-eval` runs MinerU on each paper's PDF (GPU): CALM, I-JEPA and BS-RoFormer by default, or `--paper <name>`. It counts the places where the parse changes what the paper says, against the paper's golden file in [`evals/`](../evals) (`calm-truth.md`, `i-jepa-truth.md`, `bs-roformer-truth.md`): MinerU's Markdown with every error found against the paper's LaTeX corrected. A token diff, section by section (matched by heading number, references left out), finds every difference. Spacing, LaTeX synonyms (`\le`/`\leq`), tags and a lone symbol written as text don't count. A difference that only splits or joins words, or moves maths into or out of text, is settled in code as formatting. Each remaining difference goes to the judge (`judge/parse`), which says whether it changes the meaning: an invented accent, `z` for `Z`, a lost fraction, a dropped algorithm comment or a misplaced table tick does, lost bold doesn't. Per paper, the summary table reports the meaning-changing count (also per 1,000 truth tokens) and the standard measures: **text NED** (character-level normalised edit distance, formulas and tables left out, as OmniDocBench and Nougat report it), **formulas** read exactly after normalisation (a simple stand-in for CDM), and **TEDS** / **TEDS-S** (tree edit distance similarity per table, with cell text and structure only). Per-section counts and every ruling are in `out/parse-eval/<time>.md`. `--markdown <file> --paper <name>` scores any other parse of one paper, and `--no-judge` counts every difference. How MinerU and Nemotron score is in [parsers.md](parsers.md).

Anything lost here, such as the appendix (cut along with the references), can't come back later. The fixed outline trees in [`evals/trees/`](../evals/trees) exist so that `teacher eval` doesn't depend on this stage.

## 2–4. The opening: introduction, authors, contributions

These run in [`episode.write_episode`](../src/teacher/episode.py#L126), in parallel with the method plan, and each one is told what the listener has already heard.

**Introduction.** [`_introduce`](../src/teacher/episode.py#L180-L201) rejects:
- any run of [`COPIED_WORDS`](../src/teacher/episode.py#L37) = 8 words that also appears in the abstract ([`_copied`](../src/teacher/episode.py#L345)): the abstract is the authors' text, so it must be paraphrased;
- an opening line that announces itself ("Here is the introduction:");
- anything [`tts.unspoken`](../src/teacher/tts.py#L36) flags (see §6).

**Authors.** [`_credits`](../src/teacher/episode.py#L204-L234) rejects any author name that isn't on the front page, ignoring case and punctuation. After that, code tidies the result: it drops "institutions" that are an author's name or a web address, names at most 10 people per institution, and keeps the thanks only if the front page contains "thank", "grateful" or "acknowledg".

**Contributions.** Checked only with `unspoken` ([`write_episode`](../src/teacher/episode.py#L141-L148)). The `Contributions` schema ([`episode.py#L66-L87`](../src/teacher/episode.py#L66-L87)) sets the shape: background context, then one to four items, each with a problem, what came before and what's new.

**Offline eval:** none. Look at the trace or listen.

## 5. Planning the method

From here, a PDF and a blog post go different ways ([`write_episode`](../src/teacher/episode.py#L158-L173)).

### 5a. From the wiki (any source with MinerU structure)

[`wiki.build`](../src/teacher/wiki.py#L111-L125) tags sections, finds named parts, chooses three to eight parts, writes a page per part and orders them into a pipeline. Two kinds of checks hold it:

- **While choosing parts** ([`_parts`](../src/teacher/wiki.py#L128-L168)): the chooser is asked again (up to three tries) if a method section is in no part. Parts whose names match [`SETTINGS`](../src/teacher/wiki.py#L98-L101) (config, hyperparameter, analysis, theorem…) are dropped. A name assigned "none of these" must pass a yes/no "is this a pipeline job?" call ([`wiki/job`](../src/teacher/prompts/wiki/job.md)) to become a part of its own.
- **After the build**, [`wiki.check`](../src/teacher/wiki.py#L189-L212) lists what code can see is wrong:
  - a method section that's on no page;
  - a name dropped in the merge;
  - a `hands_to` that isn't a part (fuzzy-matched first);
  - an anchor cited outside the part's own sections;
  - a `why` whose `why_quote` isn't in the source: **the reason is dropped**;
  - pipeline order with unknown or missing parts.

  The problems go into `index.md` under "Problems found in code" (`teacher wiki`). Only the unquoted reason is repaired; the rest are reported. [`episode._from_wiki`](../src/teacher/episode.py#L257-L278) then puts any part that's missing from the order at the end, and shares [`METHOD_WORDS`](../src/teacher/episode.py#L254) = 1,100 across the parts by the square root of each source's length. Each part gets at least 120 words and at most `MAX_PART_WORDS` = 400.

The quote check is [`judge._quoted`](../src/teacher/judge.py#L55-L64), the same one the eval judge uses. Every passage, split at `...` and between sentences, must have 90% of its words in order within a window of the text.

**Offline eval:** none scored. Run `teacher wiki <pdf>` and read `index.md`. Tests: [`tests/test_wiki.py`](../tests/test_wiki.py).

### 5b. From section notes (blog posts)

Notes on each chunk → one [`planner`](../src/teacher/prompts/episode/planner.md) call → a [`detailer`](../src/teacher/prompts/episode/detailer.md) per component. The only check is in [`_detail`](../src/teacher/episode.py#L237-L251): if `why_quote` isn't in the component's sources, `why` is blanked. [`_source`](../src/teacher/episode.py#L308-L316) also drops any section numbers the planner made up.

## 6. Writing the chapters

[`_how_it_works`](../src/teacher/episode.py#L281-L305) writes the big picture (checked with [`spoken_problems`](../src/teacher/part.py#L218), with numbers spelled out), then one chapter per component through [`part.explain`](../src/teacher/part.py#L169-L182): up to three calls in [`MOVES`](../src/teacher/part.py#L154-L159) order (concept 35%, intuition 25%, implementation 40% of the words). The intuition call is skipped if the page has no worked example or the part has at most one step.

What every call is expected to produce, and how:

| Rule | Where | How it is held |
|---|---|---|
| No word with a symbol or digit (`=`, `_`, `^`, `×`, Greek letters, `1/n`…) | [`tts.UNSPOKEN`](../src/teacher/tts.py#L20-L22) | retry |
| No shape read as letters ("T times N times D") | [`tts.LETTER_SHAPE`](../src/teacher/tts.py#L23-L25) | retry |
| At most [`MAX_NUMBERS`](../src/teacher/tts.py#L33) = 3 spoken numbers | [`spoken_problems`](../src/teacher/part.py#L218-L221) | retry |
| No sentence repeated (over 5 words, nearly word for word) from earlier in the chapter | [`_repeats`](../src/teacher/part.py#L199-L211) | retry |
| Numbers in digits become words ("0.5" → "zero point five") | [`tts.spell_numbers`](../src/teacher/tts.py#L44-L56) | fixed in code |
| No analogy the paper doesn't make ("imagine", "like a tapestry") | [`ANALOGY`](../src/teacher/part.py#L162) | sentence cut in code |
| No filler claim ("crucial", "at the heart of", "state of the art") | [`FILLER`](../src/teacher/part.py#L163) | sentence cut in code |
| A bracketed formula or shape is said as "(a shape the paper gives in symbols)" | [`SYMBOLIC`](../src/teacher/part.py#L164-L166) | fixed in code |

The README explains why analogies and filler are cut in code instead of rewritten: asking for a rewrite didn't stop them.

The older listener → checker round trip ([`write_part`](../src/teacher/part.py#L120-L151), prompts [`part/listener`](../src/teacher/prompts/part/listener.md) and [`part/checker`](../src/teacher/prompts/part/checker.md)) is off: [`CHECK_PARTS = False`](../src/teacher/part.py#L24). The README's "The part loop" table shows why. With it off, 65.0 facts were stated with 15.0 unsupported statements, against 62.0 and 22.3 with the round trip as it was.

## 7. `teacher eval`: does a narration state the facts?

**Question:** when the writer narrates one section, does it say what the section says, and nothing it doesn't?

**Data:** [`evals/cases.json`](../evals/cases.json) has 16 cases and 73 facts in all: 12 nodes of CALM ([`evals/trees/2510.27688v1.outline.json`](../evals/trees/2510.27688v1.outline.json)) and 4 of I-JEPA ([`evals/trees/2301.08243v3.outline.json`](../evals/trees/2301.08243v3.outline.json)). Each case has 3 to 8 facts written in spoken form. For example, for *Preventing Posterior Collapse*:

> Each dimension's KL term is replaced by the larger of itself and a fixed floor, so pushing it below the floor gives no reward.

The trees are frozen, so the outline stage doesn't add noise between runs.

**What runs** ([`commands/evaluate.py`](../src/teacher/commands/evaluate.py#L20-L134)):

1. [`_narrate`](../src/teacher/commands/evaluate.py#L137-L141) each case with [`tree.narrate`](../src/teacher/tree.py#L90-L114). For each leaf:
   - [`take_notes`](../src/teacher/tree.py#L117-L131): a note-taker, checked by a [notes verifier](../src/teacher/prompts/tree/notes_verifier.md) for up to [`NOTE_ROUNDS`](../src/teacher/tree.py#L29) = 3 rounds;
   - `write_part`, whose first drafts are logged.
2. Judge **both** the final narration and the concatenated first drafts, fact by fact ([`_judge_all`](../src/teacher/commands/evaluate.py#L176-L184)). One call per fact goes to [`judge.judge`](../src/teacher/judge.py#L32-L45) with the [`judge/judge`](../src/teacher/prompts/judge/judge.md) prompt, which returns `stated`, `missing` or `contradicted` plus a quote.
3. **Quote check:** a `stated` or `contradicted` verdict whose quote isn't in the narration ([`_quoted`](../src/teacher/judge.py#L55)) becomes `missing`, flagged. So a judge that misreads the narration can't award a fact.
4. **Grounding** ([`_ground_all`](../src/teacher/commands/evaluate.py#L153-L159) → [`judge.unsupported`](../src/teacher/judge.py#L48-L52), prompt [`judge/grounding`](../src/teacher/prompts/judge/grounding.md)): lists statements that the node's text and its descendants' ([`_source`](../src/teacher/commands/evaluate.py#L144-L150)) don't support. This catches errors that no listed fact would.

**Reading the table** (one row per case, then totals and per-agent cost from the trace):

| Column | Meaning |
|---|---|
| `stated` | facts stated / facts, per run |
| `draft`, `+`, `-` | facts stated by the first drafts; facts the final gained and lost relative to them |
| `missing`, `contra`, `unverified` | verdict counts; `unverified` = judged stated or contradicted but the quote wasn't found |
| `unsup`, `draft` | unsupported statements in the final narration and in the drafts |
| `rewritten`, `checker`, `symbols` | how many parts were sent back, and why |
| `words`, `/100w` | length, and facts stated per 100 words (density) |

The details are in `out/eval/<time>.md`: each narration, each fact's verdict with its quote, and the unsupported statements.

**Judging a change:** the README says differences of two to four facts are within run-to-run noise. Use `--repeat` and look for a clear shift in the total. `--judge claude-…` scores can't be compared with local-judge scores. `--model claude-…` gives a ceiling run.

**Tests:** [`tests/commands/test_evaluate.py`](../tests/commands/test_evaluate.py), [`tests/test_judge.py`](../tests/test_judge.py).

## 8. `teacher judge-bench`: can the judge be trusted?

Everything in §7 and §9 depends on the judge, so the judge has its own eval.

**Data:** [`evals/judge-reference.jsonl`](../evals/judge-reference.jsonl) has 197 narrations from earlier eval runs (172 by Qwen3-14B, 25 by Claude Sonnet) and 883 facts, each with Claude's verdict and quote. The verdicts are 773 stated, 103 missing and 7 contradicted.

**What runs** ([`commands/judge_bench.py`](../src/teacher/commands/judge_bench.py#L24-L67)): the candidate judges every pair through the same `judge()`, quote check included. [`agreement`](../src/teacher/commands/judge_bench.py#L75-L88) reports raw agreement, Cohen's kappa, and recall and precision per verdict. Raw agreement alone isn't enough because "stated" is 88% of the set: a judge that always said "stated" would agree 88% of the time and be useless.

**Dev/test split:** [`half`](../src/teacher/commands/judge_bench.py#L70-L72) hashes the fact text, so a fact never crosses halves. Tune the judge prompt on `--split dev` and score `--split test` once at the end.

**Current expectation:** [`JUDGE_MODEL = SCRIPT_MODEL`](../src/teacher/settings.py#L22-L25) (Qwen3-14B-AWQ). The README reports 92% agreement and kappa 0.63 on test, and the local judge is stricter than Claude. The comment in `settings.py` says "kappa about 0.7"; the two should be reconciled. Disagreements are written to `out/judge-bench/<model>.<split>.md`.

## 9. `teacher recall`: does a listener keep the method?

`teacher eval` rewards narrations that say everything. `recall` measures the other side: after one listen, does the listener keep the shape of the method? It's the only offline eval that scores **what `teacher run` actually produces**.

**Data:** [`evals/recall.json`](../evals/recall.json) maps a script name to its key ideas and reasons: BS-RoFormer 13, CALM 12, I-JEPA 12. Jeva and the weight-space episode have none yet. One example:

> Rotary position embeddings are used because absolute position embeddings may not keep their scale through the repeated switching between time and band attention.

**What runs** ([`commands/recall.py`](../src/teacher/commands/recall.py#L21-L75)), all on `JUDGE_MODEL`:

1. A **listener** ([`judge/recall`](../src/teacher/prompts/judge/recall.md)) reads the whole script and retells the method in at most ten sentences, "from the episode alone", `--repeat` = 3 times.
2. The method chapters are everything after the chapter that follows `## Contributions` ([`recall.py#L41`](../src/teacher/commands/recall.py#L41)), so the big picture is included.
3. Each idea is judged against:
   - the **method chapters**, with the strict fact judge. This gives **said**.
   - each **retelling**, with the lenient [`judge/gist`](../src/teacher/prompts/judge/gist.md) prompt (`gist=True`), where the main point is enough. This gives **kept**, averaged over the retellings.
4. **Buried** = said but not kept. The table also reports method words, spoken numbers and numbers per 100 words, the usual suspects for burying.

**Current expectation** (README): wiki-planned runs average about 16 of 37 ideas kept and 28 said, against 17 kept and 23 said for the published episodes. Differences of two to three ideas are noise, and a model keeps more than a person would.

## 10. Speech

**Inline:** [`tts.make_speakable`](../src/teacher/tts.py#L59-L61) strips headings, tags and Markdown marks, so TTS never reads markup aloud. [`chapters`](../src/teacher/tts.py#L64-L70) turns `## ` headings into ID3 chapter marks.

**Offline: `teacher audio-check <name>.clips`** ([command](../src/teacher/commands/audio_check.py#L12-L39), [checks](../src/teacher/audio_check.py#L25-L103)). It needs one WAV per spoken paragraph (it fails if the counts differ) and scores each clip:

| Measure | Expected | Flagged when |
|---|---|---|
| Whisper-small transcript vs script ([`word_error_rate`](../src/teacher/audio_check.py#L139)) | the clip says the paragraph | WER > 0.25 |
| Language | English | anything else |
| Speaker similarity (WavLM x-vector, vs the other clips or `--reference`) | one voice | below [`SAME_SPEAKER`](../src/teacher/audio_check.py#L15) = 0.86 |
| Pitch, pitch range, pace (robust z-score within the episode) | steady delivery | \|z\| > [`OUTLIER`](../src/teacher/audio_check.py#L20-L22) = 3 |

The results are written to `<name>.audio-check.md` next to the clips folder.

---

## When to run what

| You changed… | Run |
|---|---|
| a `tree/` or `part/writer` prompt | `teacher eval --server … [--only …] --repeat 3` |
| a `judge/` prompt or the judge model | `teacher judge-bench --split dev`, then `--split test` once |
| an `episode/`, `wiki/` or `part/{concept,intuition,implementation}` prompt | `teacher run … --no-audio`, then `teacher recall out/run/<name>.md` (rename it to the key in `recall.json`); `teacher wiki` and read `index.md` |
| the introduction, authors or contributions | read the script and trace; there's no scored eval |
| the voice or TTS settings | `teacher tts` / `run`, then `teacher audio-check` |
| anything | `make test` (offline, under 2 s) |

## Notes and gaps

- **`eval` and `run` have drifted apart.** `eval` exercises the outline tree and `write_part`; `run` uses the wiki and `explain`. A prompt change to the three chapter moves shows up only in `recall`.
- **`recall` keys on the file name.** `teacher recall <script>` looks up `key_ideas[script.stem]`, so a script from `out/run/` named `2510.27688.md` needs a matching key or a copy renamed to `calm-2510.27688.md`.
- **Kappa disagreement:** README 0.63 (test split) vs `settings.py` "about 0.7".
- **README says recall has "nine to thirteen" ideas per paper**; the file has 12–13.
- **Inline checks run at most once**, so an output that still breaks a rule after its retry ships anyway. The trace is the only record of this.

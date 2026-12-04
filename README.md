# Teacher

Converts ML/AI papers into an audio only format, like a podcast.

🔥🔥 _This is an experimental repo, I am currently iterating on generating narratives over any engineering work._ 🔥🔥

I am a busy parent, this helps me keep on top of reading: doing the dishes, driving and that sort of thing. No replacement for reading but better than no reading.

## Example episodes

Five episodes made entirely on one local GPU with the default settings (`uv run teacher run <pdf>`): no API calls. Each opens with the paper's name and who wrote it, then the contributions in plain English, an introduction in the episode's own words that ties them together, and how the method works. Each of these is a chapter, which podcast apps show and skip between.

| Paper | Listen | Script |
|---|---|---|
| [Continuous Autoregressive Language Models (CALM)](https://arxiv.org/abs/2510.27688) | [MP3, 11 min](episodes/calm-2510.27688.mp3) | [script](episodes/calm-2510.27688.md) |
| [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)](https://arxiv.org/abs/2301.08243) | [MP3, 11 min](episodes/i-jepa-2301.08243.mp3) | [script](episodes/i-jepa-2301.08243.md) |
| [Jeva: System One Models from First Principles](https://arxiv.org/abs/2610.18773) | [MP3, 11 min](episodes/jeva-2610.18773.mp3) | [script](episodes/jeva-2610.18773.md) |
| [Music Source Separation with Band-Split RoPE Transformer (BS-RoFormer)](https://arxiv.org/abs/2309.02612) | [MP3, 10 min](episodes/bs-roformer-2309.02612.mp3) | [script](episodes/bs-roformer-2309.02612.md) |
| [Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights](https://rikiyat.github.io/blog/weight-space-programming/) (blog post) | [MP3, 10 min](episodes/weight-space-programming-2026.mp3) | [script](episodes/weight-space-programming-2026.md) |

**Listen in a podcast app.** The episodes are a podcast feed: in a podcast app that shows MP3 chapters (AntennaPod or Pocket Casts on Android, Overcast or Pocket Casts on iPhone), add a podcast by URL and give it `https://raw.githubusercontent.com/martinritchie/teacher/main/episodes/feed.xml`. New episodes then download on their own once they are on `main`. `uv run teacher feed` rewrites the feed from `episodes/episodes.bib`: every entry with an MP3 is an episode, its MP3 served from GitHub's Git LFS.

GitHub can't play audio inside a README: the MP3 link opens the file page, where "View raw" plays it in the browser or downloads it. PDFs and MP3s are stored with [Git LFS](https://git-lfs.com), so run `git lfs install` before cloning to get the files rather than pointers.

## How it works

Everything runs locally on one NVIDIA GPU (developed on an RTX 5070 Ti, 16 GB), with one model on the GPU at a time.

1. **Read**: a PDF goes through [MinerU](https://github.com/opendatalab/MinerU). It finds the page layout, then its `MinerU2.5-Pro` 1.2B vision model, on an in-process [vLLM](https://github.com/vllm-project/vllm) engine, reads each region. The result is Markdown with LaTeX equations, HTML tables and algorithm boxes; figures are dropped but their captions kept. Blog posts go through [trafilatura](https://github.com/adbar/trafilatura). Everything from the references on is cut (which, for now, includes any appendix).
2. **Write**: a `vllm serve` subprocess runs the script model (Qwen3-14B-AWQ), and [Pydantic AI](https://ai.pydantic.dev) agents write the script. Each agent is one fixed system prompt and a typed output, used for single-turn calls; plain Python decides what to call next. Independent calls run in parallel (`PARALLEL` in `settings.py`) so vLLM can batch them. The episode has three parts, each given everything the listener has already heard, so it builds on it instead of repeating it:
   - **The paper**: from the text of the PDF's first page (pdfium, not MinerU, so first-page footnotes are kept) or a post's byline, its title, then the authors grouped by institution, and anyone the front page explicitly thanks. A name, or a word of the title, not on the page is sent back.
   - **Contributions**: from what was heard, the paper's introduction and conclusion, each contribution in plain English (the problem, what was done before, what is new), for a listener who knows ML but not the subfield.
   - **Introduction**: ties the contributions together: what the work is about, the idea at its heart and what it shows, paraphrased from the abstract (or, for a blog post, its opening). An abstract is the authors' own text, so it is never read out: an introduction that copies eight or more of its words in a row is written again.
   - **How it works**, so that the listener could implement it. The source is split at its headings into sections ([semchunk](https://github.com/isaacus-dev/semchunk) splits any over `--chunk` tokens); a note-taker summarises each, and a planner (thinking on) outlines the method as a glossary of plain names and two to seven components, each naming the sections it draws on. For each component, a detailer (thinking on) rewrites it from the full text of those sections as a concept first and an implementation second: what it does to the data, why (with the source's own sentence for it; a reason the source does not give is dropped in code), an intuition, the standard building blocks it uses, and a naive implementation of at most five steps. Then:
     - **The big picture**, its own chapter, follows one input through the whole pipeline as concepts, written from the checked components so it cannot skip a step.
     - **One chapter per component**, in three narrow calls, each continuing the last: the concept and why, the intuition, then the naive implementation, naming standard pieces (an MLP, a Transformer layer) rather than explaining them, and closing on what it hands on.

     Numbers in digits are spelled out in code (`spell_numbers`). A call whose text still has a word with a symbol in it (such as 1/n), a shape read as letters ("T times N times D") or more than three numbers is rewritten once. [`teacher recall`](#recall-what-a-listener-keeps) measures how much of the method a listener keeps.
3. **Speak**: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (82M, Apache-2.0) reads each paragraph in-process, on the GPU (about 15 seconds for an episode, model load included; on a CPU about 4 times real time), with the preset voice `am_michael` (`--voice`). Nothing about the voice is sampled, so it stays the same from paragraph to paragraph: on the Jeva episode its pitch varied 0.8 semitones from phrase to phrase, against 2.0 for the Qwen3-TTS voice it replaced, which drifted between requests. The script is Markdown with a `## ` heading per chapter; the MP3 gets a longer pause before each chapter and an ID3 chapter table (`CHAP` frames), which podcast apps show and skip between.

### Models and agents

Every model, where it runs, and every agent that calls it. **Thinking** agents run with the model's reasoning on (Qwen3's thinking mode, or Claude at effort high); **writing** agents run with it off (Claude at effort low). Agents with a typed output use JSON-schema structured output.

What runs where: the teacher CLI holds every agent, and each model runs on the one GPU in turn, or on the Anthropic API for evals.

![teacher: what runs where (C4 container view)](docs/containers.svg)

Which model does what during `teacher run`, in order. Blue calls run with thinking off, orange with it on.

![teacher run: which model does what, in order](docs/run.svg)

Both diagrams are drawn in [Excalidraw](https://excalidraw.com). Each SVG in `docs/` has its scene embedded, so it opens for editing in Excalidraw or its VS Code extension, and the `.excalidraw` file beside it is the same scene as plain JSON.

| Agent | Prompt | Mode | Output |
|---|---|---|---|
| Introduction writer | `episode/introduction` | writing | `Introduction` |
| Credits reader | `episode/credits` | writing | `Credits` |
| Contributions writer | `episode/contributions` | writing | `Contributions` |
| Section notes | `episode/section_notes` | writing | text |
| Planner | `episode/planner` | thinking | `Method` |
| Detailer | `episode/detailer` | thinking | `Detail` |
| Splitter | `tree/splitter` | thinking | `Split` |
| Note-taker | `tree/note_taker` | writing | `Notes` |
| Notes verifier | `tree/notes_verifier` | thinking | `Problems` |
| Big picture writer | `episode/big_picture` | writing | text |
| Concept, intuition and implementation writers | `part/concept`, `part/intuition`, `part/implementation` | writing | text |
| Writer (outline tree) | `part/writer` | writing | text |
| Listener | `part/listener` | writing | `Reconstruction` |
| Checker | `part/checker` | thinking | `Problems` |
| Episode listener (`teacher recall`) | `judge/recall` | writing, `settings.JUDGE_MODEL` | text |
| Judge | `judge/judge` | thinking, `settings.JUDGE_MODEL` (Qwen3-14B) | `Verdict` |
| Grounding checker | `judge/grounding` | thinking, `settings.JUDGE_MODEL` | `Problems` |

### The outline tree (in progress)

`teacher run` plans the method from short notes, which loses things. Its replacement, not yet wired into `run`, breaks the source down the way you would by hand:

1. **Top level**: the source's own top-level sections, found from heading numbers in code.
2. **Recursion**: for each section, a splitter (thinking on) reads its text and lists its subsections, each as a title and the exact words it starts with, or none if it is one idea. It writes nothing else. Code cuts the text at those words, and each piece is broken down in turn, until it is one idea, under 1,500 characters, or four levels deep.
3. **Narration** of a node, leaf by leaf: a note-taker writes one fact per item from the leaf's text, and a separate verifier (thinking on) lists what the notes miss or get wrong against the text; the note-taker revises until the verifier finds nothing, or for at most three rounds. A part is then written from the notes, listened to and checked as above.

`teacher outline` builds the tree, `teacher narrate` narrates one node of it, and `teacher eval` scores narrations against facts (see [Iterating on prompts](#iterating-on-prompts)).

## Code

[`commands/run.py`](src/teacher/commands/run.py) is the place to start: it reads as the data flow, one line per stage. Each command is one thin file in `commands/`, registered in [`cli.py`](src/teacher/cli.py); the work is in the modules below it, which import only each other's public names.

| Module | Does |
|---|---|
| `commands/` | `run`, `batch`, `outline`, `narrate`, `eval` (`evaluate.py`), `judge-bench`, `parse-eval`, `tts`, `audio-check` and `serve`: options, files in and out, nothing else |
| `source.py` | Fetch a path or URL, convert a PDF (MinerU), HTML (trafilatura) or Markdown file, cut the references; the first page's text, for the authors |
| `episode.py` | The `run` script, in chapters: chunking, introduction, authors, contributions, then notes → planner → detailer → a checked part per component |
| `tree.py` | The outline tree: top-level sections, recursive splitting, the notes loop, narrating a node |
| `part.py` | One spoken part, shared by both: writer, numbers spelled in code, one rewrite if symbols remain (listener and checker behind `CHECK_PARTS`); the `Brief` it is written from |
| `judge.py` | The fact judge for `eval`, and the check that its quote is in the narration |
| `llm.py` | Talking to the model: `agent(name)`, `ask` (one traced call), `ask_until` (ask, check, ask again with the problems), `parallel` |
| `tts.py` | Strip markup into paragraphs and chapters, synthesise them, write `.md` and `.mp3` with chapter marks; the check for words TTS reads badly |
| `servers.py` | Start a vLLM server for the length of a `with` block, or use a running one |
| `results.py` | The append-only eval log, `evals/log.jsonl` |
| `settings.py` | Models, limits, server flags, sampling, parallelism, environment |

## Prompts

Everything the models see is in `src/teacher/prompts/`, as [Jinja2](https://jinja.palletsprojects.com) templates, one folder per stage. An agent named `part/writer` has `part/writer.md` as its instructions, starting with a `# Title` line, and `part/writer_task.md` as the message of each call, built from tagged blocks such as `<source>`, `<heard>`, `<draft>` and `<problems>`. Blocks used by more than one prompt are in `_shared/` and pulled in with `{% include %}`: the spoken-output rules (`spoken.md`), the plain-words rule for notes and plans (`plain.md`), the problems from a check (`problems.md`), and the component and outline blocks.

| Folder | Agents | Used by |
|---|---|---|
| `episode/` | `introduction` writer, `credits` reader, `contributions` writer, `section_notes`, `planner`, `detailer` | `run` |
| `tree/` | `splitter`, `note_taker`, `notes_verifier` | `outline`, `narrate`, `eval` |
| `part/` | `writer`, `listener`, `checker` | `run`, `narrate`, `eval` |
| `judge/` | `judge`, `grounding` | `eval`, `judge-bench` |

## Usage

```bash
uv run teacher run https://arxiv.org/abs/2510.27688 --minutes 20   # script and MP3
uv run teacher run paper.pdf --no-audio                             # script only
```

`teacher run` takes a PDF path, PDF URL, arXiv abs URL or blog post URL.

### Requesting an episode

[`episodes/episodes.bib`](episodes/episodes.bib) is the show's list of papers. To request an episode, add its BibTeX citation there (the arXiv page's "Export BibTeX Citation" gives one) and merge it. `uv run teacher batch` then makes an episode for every entry without `episodes/<key>.mp3`, read from its arXiv `eprint`, else its `url`, else its `doi`, and copies the script and MP3 in as `episodes/<key>.md` and `.mp3`. `--dry-run` lists what it would make.

On GitHub, [`.github/workflows/episodes.yml`](.github/workflows/episodes.yml) does this on a self-hosted runner, the PC with the GPU: on a push to `main` that changes `episodes.bib`, every three hours, or when started by hand. It commits the new episodes to `main`. The pipeline needs about 15 GiB of free GPU memory (`MIN_FREE_GPU_GIB`), so a desktop session or a game is often enough to stop it. Then `teacher batch` makes nothing and exits with code 75, the workflow succeeds without a commit, and the next scheduled run tries again. Starting a game while an episode is being made can still run either out of memory.

The workflow never runs for pull requests, since code from a fork must not run on a home PC. To set up the runner:

1. On GitHub, Settings → Actions → Runners → New self-hosted runner (Linux, x64) shows the download and a one-hour registration token. Follow it, and at `./config.sh` add `--labels gpu`.
2. Run it as a service, so it starts at boot whether or not anyone logs in: `sudo ./svc.sh install $USER && sudo ./svc.sh start`. It runs as you, so it shares your `uv` cache, Hugging Face models and `~/.local/bin` (uv, git-lfs).
3. Settings → Actions → General → "Approval for running fork pull request workflows from contributors": choose "Require approval for all external contributors", so a fork's pull request can never bring its own workflow onto the runner without you approving it.
4. Optional, for phone notifications through [ntfy](https://ntfy.sh): a repository secret `NTFY_TOPIC` holding your topic. The workflow then sends one when an episode is made, when a request is waiting for the GPU (not on scheduled retries), and when it fails.

| Option | Default | |
|---|---|---|
| `--model` | `Qwen/Qwen3-14B-AWQ` | The script model: a Hugging Face model that vLLM serves, or `claude-*` on the Anthropic API (see [Models](#models)) |
| `--voice` | `am_michael` | Kokoro voice; the first letter is the accent (`a` American, `b` British), e.g. `am_fenrir`, `bm_george`, `bm_lewis` |
| `--minutes` | `25` | Upper limit on the length of the audio. Each method part's word target comes from the outline (capped at 300 words) and only shrinks if the total does not fit |
| `--chunk` | `4000` | Max source tokens per section; longer sections are split. Lower it if vLLM rejects a call as too long |
| `--no-audio` | off | Stop after the script |
| `--server` | none | URL of a running `teacher serve`; skips starting vLLM |
| `--out` | `out/run` | Output directory |

`teacher run` sets these environment variables unless you set them yourself:

| Variable | Value | Why |
|---|---|---|
| `VLLM_USE_FLASHINFER_SAMPLER` | `0` | FlashInfer compiles with the system `nvcc`, and Blackwell GPUs need CUDA ≥ 12.9 |
| `CUDA_CACHE_MAXSIZE` | 4 GiB | The driver's cache of kernels compiled for this GPU. Our models need about 1.4 GB; at the default 1 GiB, kernels are evicted and recompiled, and a vLLM start stalls up to a minute in CUDA-graph capture |
| `MINERU_PROCESSING_WINDOW_SIZE` | `8` | Pages held in RAM at once |
| `TORCHINDUCTOR_COMPILE_THREADS` | `1` | Keeps the vLLM compile step's RAM down |
| `MINERU_TELEMETRY_DISABLED` | `1` | MinerU sends usage telemetry by default |

## Models

Each model family has a profile in `settings.PROFILES`, matched by the start of the model's name: its `vllm serve` flags, and the model settings for agents that write and for agents that plan or check. `Qwen/Qwen3-` is set up for local vLLM; `claude-` runs on the Anthropic API, with effort `low` for writing and `high` for planning and checking, and a server-side fallback model if Claude declines a request. To try another family, add its profile; an unknown family stops with an error naming `PROFILES`.

Claude models need an Anthropic API key, read from the `CLAUDE_API_KEY` environment variable or a `CLAUDE_API_KEY=...` (or `export CLAUDE_API_KEY=...`) line in the repo's `.env`, which git ignores.

## Outputs

Everything a command writes goes under `out/`, which git ignores:

| Path | Written by | Contents |
|---|---|---|
| `out/run/<name>.md`, `.mp3` | `run` | The script and the audio |
| `out/<command>/<name>.trace.jsonl` | every command | Every model call, one JSON line each: the agent (such as `part/writer`), the model, the message, the reply, any error, its seconds, its input and output tokens, and why each model request ended (`finish_reasons`, such as `length` at the token cap). A call that needed more than one request also keeps every request and reply (`messages`), the failed attempts' reasoning included. Also each server's startup seconds and, for `run`, the seconds of each stage (read, narrate, tts), for benchmarking. The first place to look when a part comes out wrong |
| `out/outline/<name>.outline.md`, `.json` | `outline` | The nested headings; the tree with each node's text |
| `out/narrate/<name>.<node>.md` | `narrate` | The narration of one node |
| `out/eval/<time>.md` | `eval` | The score table, each narration, and each fact's verdict with the judge's quote |
| `out/parse-eval/<time>.md`, `<time>.<paper>.parsed.md` | `parse-eval` | The summary table, then per paper the differences per section and every ruling; each paper's parse |
| `evals/log.jsonl` (in git) | `parse-eval` | One line per paper per run, appended, never rewritten (see [The eval log](#the-eval-log)) |
| `out/<command>/script-model.log`, `out/serve.log` | servers | vLLM logs |

## Setup

Requires Linux, an NVIDIA GPU, and about 8 GB of free RAM.

```bash
uv sync
```

Model weights download on first use: MinerU's to `~/.mineru`, the others to `~/.cache/huggingface`. Each vLLM engine compiles on its first start, which takes a few minutes; later starts take about 30 s to 2 min. Server logs are written next to each command's outputs (see [Outputs](#outputs)).

## A wiki of the paper (in progress)

`teacher run` plans the method from short notes on each section, and in one call does too much: it misses method text outside the architecture sections, such as a system overview or a training data step. `teacher wiki <source>` builds a structured view of one paper to plan from instead, after [Karpathy's LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f):

1. **Structure, not Markdown.** MinerU's typed blocks (text, equation, algorithm, table and figure captions, footnotes) are kept, not flattened (`Paper.structure`). Code builds the section tree from heading numbers (`paper.py`), and every block gets an anchor such as `p2.b7`. The structure is cached in `out/wiki/<name>/structure.json`, so a rerun skips MinerU.
2. **Narrow calls** (`wiki.py`, prompts in `prompts/wiki/`): each section is tagged method, context or evaluation; each method section lists the topics it covers (**find topics**); one call collates them into three to eight top-level parts from the outline, where a part can be inside another, following the paper's own nesting (**collate topics into parts**); each topic is filed under one part by its own call, whose answer can only be a part's name (**file each topic under a part**); one call walks the data from raw input to final result, and each step is filed under a part too; each part gets a page from the full text of its sections (what it does, why with a quote, an intuition, inputs and outputs, what it hands to, a naive implementation, terms, numbers, anchors), where a part with parts inside it gets the overview and they get the detail; one call orders the top-level parts as data flows through them.
3. **Checks in code**: every method section is on some page, every topic was filed, the nesting has no loops or unknown parts, every anchor is in the part's sections, every link is to a part, every reason is quoted from the source (or dropped), and every top-level part is in the pipeline.

It writes `index.md`, `pipeline.md`, `parts/<part>.md` and `sections/<id>.md` in `out/wiki/<name>/`.

`teacher run` plans from the wiki whenever the source has MinerU's structure (a PDF): the notes, planner and detailer are skipped, the parts are the chapters, top-level parts in pipeline order and each followed by the parts inside it, each page is its chapter's brief and each part's sections its source, and 1,100 words are shared out across the chapters by source length. A blog post still goes through the notes and planner. The read source is cached in `<out>/<name>.source.json`, so a rerun skips MinerU.

Choosing parts took several tries, because one broad call varies from run to run. The collator lists each part's sections and is asked again if a method section is in none; each topic is filed only among the parts covering its section, or "none of these", which a yes/no call must confirm is a pipeline job (preparing the input, turning the output into the result, a loss, training data) before it becomes a part; parts that are only settings, setup, analyses or theorems are dropped; each page must cover the topics filed under it. In the chapters, sentences with an analogy ("imagine", "like a tapestry") or a filler claim ("crucial", "at the heart of") are cut in code, since asking for a rewrite did not hold.

On the recall eval (kept judged by an idea's gist), eight wiki runs averaged about 16 of 37 key ideas kept and 28 said, against 17 kept and 23 said for the published episodes: the wiki chapters say more of the method, but the difference in what a retelling keeps is within the run-to-run noise (two to three ideas).

## Iterating on prompts

A full `teacher run` takes a quarter of an hour or more. To change a prompt and see the effect in minutes:

```bash
uv run teacher serve                     # once, in its own terminal: keeps the script model on the GPU
uv run teacher eval --server http://127.0.0.1:8000                    # every case, about 3 minutes
uv run teacher eval --server http://127.0.0.1:8000 --only "energy"    # one case, about a minute
uv run teacher narrate evals/trees/2510.27688v1.outline.json --node "3.3.2" --server http://127.0.0.1:8000
uv run teacher outline paper.pdf --server http://127.0.0.1:8000       # a new tree; also takes a .md file
```

`evals/cases.json` lists nodes of two papers, each with three to six facts its narration must state; `evals/trees/` holds the outline trees they come from, kept fixed so runs are comparable. `teacher eval` narrates each node with `--model`, then a fixed judge (`settings.JUDGE_MODEL`, whatever model narrates) checks one fact per call: `stated`, `missing` or `contradicted`, with a quote from the narration that code checks is really there, sentence by sentence. A verdict whose quote is not in the narration counts as missing. The judge is the local Qwen3-14B, on the narrator's own server, so evals need no API; `--judge claude-sonnet-5-5` judges with Claude instead. Scores from the two judges are not comparable.

The judge was chosen with `teacher judge-bench`, which replays 883 verdicts Claude gave in earlier evals (`evals/judge-reference.jsonl`) through a candidate and reports agreement, Cohen's kappa (agreement beyond what the two verdict mixes give by chance) and per-verdict recall and precision, with every disagreement written out. The set is split by fact into `--split dev`, for tuning the judge prompt, and `--split test`, scored once at the end. On the test half Qwen3-14B agrees with Claude on 92% of facts, kappa 0.63, and is stricter: about four in ten of the facts it calls missing, Claude called stated. It shows no preference for its own narrations. Laya, Liquid's d1-2B (zero-shot) and Nemotron 3.5 Bolt E4B agreed less (kappa 0.23 to 0.55). The score varies from run to run, because each run writes new narrations, so judge a prompt change by a clear shift in the total, not by single facts. `--note-rounds 0` turns off the notes verifier, to measure what it adds. `--model claude-sonnet-5-5` narrates with Claude instead of the local model: a ceiling run, to see how much of the gap is the model and how much the prompts. Model calls in flight are capped at `PARALLEL` across all threads.

### Parsing: how well a PDF is read

Everything downstream is written from the parse, so a formula MinerU misreads is narrated wrong. `teacher parse-eval` runs MinerU on three papers (CALM, I-JEPA and BS-RoFormer) and scores each parse against its golden file in `evals/`: `<paper>-truth.md` is MinerU's own Markdown with every error found against the paper's arXiv LaTeX source corrected, so MinerU's layout and formatting choices don't count as mistakes.

```bash
uv run teacher parse-eval                         # all three papers: MinerU on the GPU, then the judge; about 5 minutes
uv run teacher parse-eval --paper calm --markdown other-parse.md   # score another parser's output for one paper
uv run teacher parse-eval --no-judge              # count every difference, without the judge
```

The PDFs are read from `papers/<name>/`, which git ignores: download CALM ([2510.27688v1](https://arxiv.org/abs/2510.27688)), I-JEPA ([2301.08243v3](https://arxiv.org/abs/2301.08243)) and BS-RoFormer ([2309.02612v2](https://arxiv.org/abs/2309.02612)) into folders starting `CALM`, `JEPA` and `BS-RoFormer` first.

A token diff, section by section (matched by heading number; references left out), finds every difference. One that only changes formatting (a word split or joined, maths written as text, a LaTeX synonym) is settled in code; the judge (`judge/parse`, the local Qwen3-14B) rules on the rest: an invented accent, `z` for `Z`, a lost fraction or a misplaced table tick changes the meaning, lost bold doesn't. Each paper gets:

| Column | |
|---|---|
| `diffs`, `tokens`, `changed` | differences from the truth, their size, and how many the judge says change the meaning |
| `/1k tok` | meaning-changing mistakes per 1,000 tokens of the truth, to compare papers of different lengths |
| `text NED` | character-level normalised edit distance over the text, formulas and tables left out, as OmniDocBench and Nougat report it |
| `formulas` | formulas read exactly once normalised, of all formulas in the truth (a simple stand-in for CDM, which renders them) |
| `TEDS`, `TEDS-S` | tree edit distance similarity per table (PubTabNet's measure), with cell text and on structure only; a lost table scores 0 |

How MinerU and other parsers score is in [docs/parsers.md](docs/parsers.md). A rerun of the judge moves a paper's count by a few, so compare clear shifts.

### The eval log

`evals/log.jsonl` keeps every eval result, one JSON line each: the time, the eval, the branch and commit (and `dirty` if the tree had uncommitted changes), then the eval's own fields (for `parse-eval`: paper, parser, judge, and each column above, with the path of the full report). Lines are only ever appended, never edited or removed, so the file is the history of how each measure moved, across branches. Git merges it as a union (`.gitattributes`), so lines appended on two branches are both kept. An eval reports to it with `results.log_result(eval_name, **fields)`; unit tests write to a temporary log instead.

```bash
jq -c 'select(.eval == "parse-eval") | [.time[:10], .branch, .paper, .parser, .changed, .text_ned, .teds]' evals/log.jsonl
```

### Recall: what a listener keeps

`teacher eval` counts facts stated, so a narration that reads out every layer and setting scores well, yet is hard to follow from one listen. `teacher recall` measures the other side. A listener model reads a whole episode script and retells the method, how it is trained and why each part is there, in at most ten sentences and only from what the episode said. The judge then checks each of the paper's key ideas and reasons (`evals/recall.json`, written from the papers, nine to thirteen each) against the method chapters (**said**) and against the retelling (**kept**, over three retellings); an idea said but not kept is **buried**. The table also shows the method chapters' length and how many numbers they read out.

```bash
uv run teacher recall                                   # every episode in evals/recall.json
uv run teacher recall episodes/bs-roformer-2309.02612.md --server http://127.0.0.1:8000   # one; its file name is its key
```

A model keeps more than a person on one listen, so it undercounts burying, and one script is one sample: differences of two ideas are within noise.

## Development

```bash
make test             # unit tests: under 2 seconds, offline, no GPU
make test-functional  # functional tests: real MinerU, Kokoro, tokenizer and server processes; minutes, on the GPU
make test-all         # both
make coverage         # unit tests with a coverage report: missing lines in the terminal, and htmlcov/index.html
make check            # ruff format and lint
```

Unit tests are for feedback on every change: plain `uv run pytest` runs only them. They run in airplane mode: a socket to anything but loopback fails the test. The script model is a pydantic-ai FunctionModel whose replies follow each agent's phase, speech returns silence, tokens are counted as words, and the CALM PDF reads as `tests/data/calm-short.md`, a short version of MinerU's Markdown of it (`tests/data/calm.md`). Tests that only read what a default run did share one run (the `episode_run` fixture), since each stub call costs about 3 ms of pydantic-ai.

A test that needs a real model, the GPU, the network or real processes and signals is marked `@pytest.mark.functional`. One of them checks that MinerU still converts the PDF to `tests/data/calm.md`'s headings; if MinerU's output changes, save the new output there. Stop `teacher serve` before `make test-functional` (`pkill -f "teacher serve"`), since its tests load models on the GPU.

`tests/` mirrors `src/teacher/`: `tests/test_tree.py` specifies `tree.py`, `tests/commands/test_run.py` specifies `commands/run.py`, and so on. Shared fixtures are in `tests/conftest.py`. Helpers that tests call directly are in `src/teacher/testing.py`: tests run in pytest's `importlib` import mode, where test modules cannot import each other, and pytest's docs recommend keeping such utilities with the library code. Coverage leaves that file out.

### The part loop

Each part used to go through a round trip: a listener wrote pseudocode from the narration alone, a checker compared it with the source, and the writer rewrote the part to fix what the checker found. `teacher eval` now judges each case's first drafts as well as the final narration, and a grounding checker lists statements the node's text does not support, so the loop's value can be measured. Four settings, three runs each, on the 16 eval cases (73 facts), judged by the local Qwen3-14B:

| Setting | Facts stated (mean) | Unsupported statements | Listener and checker time |
|---|---|---|---|
| A: the round trip, as it was | 62.0 | 22.3 | 1,293 s |
| B: A, with numbers spelled in code instead of by a rewrite | 64.3 | 18.0 | 1,287 s |
| C: B, and the writer told to add no claims the source does not make | 63.7 | 17.0 | 1,502 s |
| D: C without the listener and checker (the default) | 65.0 | 15.0 | none |

In A, 22 of 47 rewrites were for digits alone, and the rewrites added unsupported statements ("simple but effective", "this ensures that the model scales") while gaining about one fact. Once the writer stopped adding claims of its own (C), its first drafts stated as many facts as the checked parts and had fewer unsupported statements (12.7 against 17.0). The differences between B, C and D are close to the run-to-run spread (two to four facts), but each step moved both measures the right way. Reports are in `out/loop/`. The listener and checker are one setting away (`CHECK_PARTS = True`), for papers where implementability by ear needs the round trip.

## Development plan

- Wire the outline tree into `teacher run`: choose the method's branches, narrate their leaves in order, and give each parent a short spoken signpost of its parts.
- Keep the appendix: cut only the reference list, so implementation details (such as I-JEPA's Appendix A) reach the outline.
- Benchmark vLLM against TensorRT-LLM for the script model on this GPU: throughput, time per episode, and eval score. Check first that TensorRT-LLM runs a 4-bit AWQ model on consumer Blackwell (SM120); one report says only vLLM and SGLang do, through Marlin.
- A steadier eval: run each case several times (`--repeat`). A majority of three judge verdicts per fact did not agree with Claude better than one verdict.
- Narration fixes the eval points at: symbols spelled out as words ("mu", "g phi"), and estimator details (weights, signs, sums) that the notes verifier lets through.

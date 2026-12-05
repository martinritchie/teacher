# The data walk as the episode's spine: interfaces

Goal: a listener can rebuild the paper's core method from the episode alone, while doing something else with their
hands. The episode follows the data from raw input to final output, one segment per walk step, and says *why* each
step exists before *what* it does. Exact sizes and hyperparameters are left to the paper.

Constraint: everything runs on one 16 GB GPU with Qwen3-14B (`settings.SCRIPT_MODEL`, context 16k tokens). Every
call starts fresh, so it must be small and self-contained: one narrow model call, then checks in code.

## Pipeline

```
parse (MinerU -> Sections of anchored Blocks)      paper.py     unchanged
  -> tag sections, drop evaluation                  wiki.py      wiki.build (only tags while WIKI_PARTS is off)
  -> steps(): inference walk -> gap check (one yes/no per uncited paragraph, then a placer)
              -> training walk (told the inference names) -> refine (one call per step: split into stages)
              -> de-dupe -> drop gap steps a training step cites -> ids   walk.py
  -> lookup(step) + keys + details per step, parallel   lookup.py    one yes/no per own or candidate block
  -> write_step(step, blocks, note) in order        spine.py     running Note threaded through
  -> missing(step, segment, source) (3 votes per item, details included; plus is the opening reason in the source)
     -> one rewrite; keep the version with fewer misses
  -> episode: opening chapters, a spoken step list built in code ("The big picture"), one chapter per step
```
`teacher run --no-spine` (episode.SPINE = False) runs the old path: topic/collate/file/job/page/pipeline
(wiki.WIKI_PARTS follows `not SPINE`) and per-part chapters. Flags in walk.py: SPLIT, REFINE, GAPS, MAX_STEPS.

## Types and functions (change only through the PM)

```python
# walk.py
class Step(BaseModel):            # also the shape of evals/gold/<paper>/walk.json steps (extra keys ignored)
    id: str                       # "i1".. inference, "t1".. training, assigned by code in order
    phase: Literal["inference", "training"]
    name: str; input: str; does: str; output: str
    why: str = ""                 # the problem this step solves, if the paper gives or implies one
    anchors: list[str]            # real anchors only; an unanchored step is kept and recorded as walk_problem
    key: list[str] = []           # filled by lookup.keys
    details: list[str] = []       # filled by lookup.details: 3-6 operations a coder needs, in order, quote-checked

def keep(sections, llm) -> list[Section]                      # tag, drop evaluation
def walk(sections, llm, phase, tagged=False, after=()) -> list[Step]
def steps(sections, llm, tagged=False) -> list[Step]          # both phases, inference first

# lookup.py
def index(sections) -> dict[str, Block]
def lookup(step, sections, llm) -> list[Block]                # paper order; the own anchors judged about the step (the first if none)
def keys(step, blocks, llm) -> list[str]                      # 1-3 terms copied from the blocks (code-checked)
def details(step, blocks, llm) -> list[str]                   # <= 6 operations, each backed by a quote from the blocks
def tokens(blocks) -> int

# spine.py
class Note(BaseModel): data: str; built: list[str]           # data now; one fact (<= 15 words) per earlier step
class Segment(BaseModel): step: str; text: str; note: Note    # note after this step: built grows by one
def write_step(step, blocks, note, llm, problems=(), draft=None) -> Segment   # with draft+problems: a rewrite

# coverage.py
def missing(step, text, llm, votes=3, source="") -> list[str]  # problems: items not in text; an opening reason not in source
def grounded(text, source, llm, votes=3) -> bool              # the opening's reason is given or implied by the source
def structure_problems(steps, segments, blocks_by_step, source_text) -> list[str]   # code only
```

## Writing rules (step writer)

- Start with the problem: the step's own why; with none, what the next step needs from it. Never an invented reason.
- Say each detail in order: a listener must be able to code the step. Words: 110 to 200, plus 35 per detail, at most 380.
- A step that splits, stacks, reshapes or joins the data follows one tiny case through it.
- At most two numbers in a segment, ideally inside a tiny worked example ("imagine four frames of audio").
- Never read out lists of dimensions or hyperparameters; point to the paper once, and only if the blocks hold sizes (code cuts the rest).
- No padding: a sentence that only says what something "ensures" or "helps" is sent back.
- No hyperparameter recap at the end.
- Short sentences, plain words: it must work by ear (no symbols or digits: `tts.unspoken` checks).

## Evals: `teacher intrinsic <walk|lookup|writer|coverage>`

One command each, printing a short pass/fail table; details in `out/intrinsic/<eval>-<stamp>.md`. Gold is in
`evals/gold/<paper>/` (user-checked; never edit it without the user): `structure.json` (the parse), `walk.json`,
`lookup.json`, `writer.json`, `script.json`, `details.json` (the implementable details per gold step; `teacher rebuild`
reports depth from it, and the writer eval checks each segment says >= 3/4 of them). Gold steps may omit `phase` (it follows from the id prefix). Steps marked `"optional": true` count when matched but are not required.
Each eval module is `teacher/intrinsic/<eval>.py` with `run(gold: Path, llm, repeat: int) -> list[Row]`.

## Speed (2026-12-04)

- One shared `teacher serve` and several runs or eval repeats at once fill the server: at 8 slots it ran 7.4
  requests on average with ~10 queued and the KV cache 22% full (generation ~510 tokens/s, against ~230 with one
  run). The next limit is `--max-num-seqs 8`, not memory.
- The coverage judge is ~72% of a run's output tokens (one thinking call per item, 3 votes, ~330 tokens each).
  Its thinking is now off by default (`TEACHER_COVERAGE_THINKS=1` turns it back on). `teacher intrinsic coverage`,
  2 runs: thinking on 572 s, false flags 0.10, removed keys and steps all caught; off 50 s, false flags 0.04, all
  caught (against the draft script.json, not yet user-checked). Depth numbers before this change used thinking on:
  rescore old scripts with the same setting when comparing.
- Speculative decoding: an n-gram draft gave nothing (237 vs 230 tokens/s; 11-19% of drafts accepted, the output
  is mostly thinking). An EAGLE-3 head (AngelSlim/Qwen3-14B_eagle3, 1.2 GB) is downloaded but untested; it helps
  most when few requests run at once.

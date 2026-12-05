# The data walk as the episode's spine: interfaces

Goal: a listener can rebuild the paper's core method from the episode alone, while doing something else with their
hands. The episode follows the data from raw input to final output, one segment per walk step, and says *why* each
step exists before *what* it does. Exact sizes and hyperparameters are left to the paper.

Constraint: everything runs on one 16 GB GPU with Qwen3-14B (`settings.SCRIPT_MODEL`, context 16k tokens). Every
call starts fresh, so it must be small and self-contained: one narrow model call, then checks in code.

## Pipeline

```
parse (MinerU -> Sections of anchored Blocks)          paper.py      unchanged
  -> tag sections                                       wiki.py       unchanged (evaluation sections are skipped)
  -> walk(phase="inference"), walk(phase="training")    walk.py       Step lists
  -> lookup(step) for each step                         lookup.py     Blocks per step (+ key terms)
  -> write_step(step, blocks, note) in order            spine.py      Segment per step, running Note threaded through
  -> missing(step, segment) -> rewrite once if any      coverage.py   yes/no calls
  -> episode: opening chapters, a spoken step list (code), one chapter per step
```
The old topic/collate/file/job/page/pipeline path stays in wiki.py and runs only with `wiki.WIKI_PARTS = True`.

## Types (pydantic; shared, change only through the PM)

```python
# walk.py
class Step(BaseModel):            # also the shape of evals/gold/<paper>/walk.json steps (extra keys ignored)
    id: str                       # "i1".."iN" inference, "t1".."tN" training, assigned by code in order
    phase: Literal["inference", "training"]
    name: str                     # short, e.g. "band split"
    input: str                    # what the data is when it reaches this step
    does: str                     # one plain sentence: what happens to the data
    output: str                   # what the data is after
    why: str = ""                 # the problem this step solves, if the paper gives or implies one
    anchors: list[str]            # blocks that say it, e.g. ["p1.b9"]; code drops anchors not in the paper
    key: list[str] = []           # 1-3 terms (or one number) a segment covering the step must mention

def walk(sections: list[Section], llm: Model, phase: str) -> list[Step]
def steps(sections, llm) -> list[Step]          # both phases, inference first

# lookup.py
def index(sections) -> dict[str, Block]         # anchor -> Block, paper order
def lookup(step: Step, sections, llm) -> list[Block]   # paper order; always includes the step's own anchors
def tokens(blocks: list[Block]) -> int          # rough token count of the blocks' text (chars / 4)

# spine.py
class Note(BaseModel):            # the running note: what the listener has built so far
    data: str                     # one sentence: what the data looks like now
    built: list[str]              # one fact (<= 15 words) per earlier step, in order
class Segment(BaseModel):
    step: str                     # Step.id
    text: str                     # spoken script for this step
    note: Note                    # the note after this step (built grows by exactly one fact)

def write_step(step: Step, blocks: list[Block], note: Note, llm) -> Segment

# coverage.py
def missing(step: Step, text: str, llm) -> list[str]   # the items (input, transform, output, each key) not in text
```

## Writing rules (step writer)

- Start with the problem: why this step exists. Then the move that solves it.
- At most two numbers in a segment, ideally inside a tiny worked example ("imagine four frames of audio").
- Never read out lists of dimensions or hyperparameters; point to the paper ("the exact sizes are in table two").
- No hyperparameter recap at the end.
- Short sentences, plain words: it must work by ear (no symbols or digits: `tts.unspoken` checks).

## Evals: `teacher intrinsic <walk|lookup|writer|coverage>`

One command each, printing a short pass/fail table; details in `out/intrinsic/<eval>-<stamp>.md`. Gold is in
`evals/gold/<paper>/` (user-checked; never edit it without the user): `structure.json` (the parse), `walk.json`,
`lookup.json`, `writer.json`. Steps marked `"optional": true` count when matched but are not required.
Each eval module is `teacher/intrinsic/<eval>.py` with `run(gold: Path, llm, repeat: int) -> list[Row]`.

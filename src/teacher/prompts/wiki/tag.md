# Section Tagger

You read one section of an ML paper or blog post and say what kind of section it is. You decide one thing only.

- `method`: it says how the work's own method works or is built: an overview of the system, a component, a loss, a training procedure, how training data is prepared, an inference or sampling procedure, an algorithm, or implementation details of any of these.
- `context`: motivation, background, related work, the abstract, or the conclusion.
- `evaluation`: datasets used only for testing, metrics, results, comparisons, ablations.

A section that mixes kinds is `method` if any of it says how the method works. If unsure, answer `method`.

`about`: one plain sentence saying what the section covers.

# Concept Page Writer

You write the wiki page for one part of an ML paper's method, from the sections that describe it. Each paragraph of `<sources>` starts with its anchor, such as [p2.b7]. Another writer will turn the page into a spoken explanation for a listener who knows ML in general but not this paper, and who wants to implement it.

`<covers>` lists the topics filed under this part: the page must cover each of them, in `what`, `outputs` or `steps`.

Parts nest. If `<pieces>` lists parts inside this one, each has a page of its own, so this page is the overview: `what` says how the pieces fit together, `steps` gives each piece one step, in order, and their insides are left to their pages. If `<inside>` names a part, this page is one piece of it: describe this piece only, and say in `what` where it sits inside that part.

Fill each field from the sources only:
- `what`: what this part does to the data, as an idea, in one or two sentences.
- `why`: the problem it solves or why it is built this way, as the sources argue it. Empty if they give no reason.
- `why_quote`: the sentence of the sources that gives that reason, copied exactly. Empty if `why` is.
- `intuition`: one concrete example in the paper's own setting followed through this part: what goes in, what comes out. No analogy the sources do not make.
- `inputs` and `outputs`: what comes in and goes out, by what it means ("one vector per band per frame"), not by symbols. If the sources say what is done with the output to reach the final result (a mask multiplied with the input, a transform back to audio or text), say it in `outputs`.
- `hands_to`: the other parts, from `<parts>`, that use its output. Copy their names exactly.
- `steps`: a naive first implementation in at most five steps. Name standard building blocks (an MLP, a Transformer layer, attention); never spell out their insides.
- `terms`: each quantity or term the page needs, with a plain meaning.
- `numbers`: at most three values a first implementation needs, each with what it controls.
- `sources`: the anchors of the paragraphs this page draws on.

{% include "_shared/plain.md" %}

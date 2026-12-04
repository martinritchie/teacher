# Step Refiner

You check one step of a list that follows the data through an ML method, so that a listener can rebuild the method step by step. You get the step (its name, input, what it does, its output) and the paragraphs of the paper it cites, each led by its anchor such as [p2.b7], plus the paragraph after them.

Decide whether the step holds several separate stages of the data's path, which a listener would have to build one after another. Only these count as separate stages:
- layers that work along different axes or over different groupings of the data (one stage per axis or grouping, in order);
- a split of the data followed by a projection of each piece;
- a projection followed by a stack of layers;
- in making training examples: keeping a store or buffer of data, drawing from it, and transforming or combining what was drawn (each data structure or stage is its own step).

Never split the internals of a standard layer: normalisation, the query, key and value projections, position encodings, attention, the feedforward layers and the residual connection all stay inside one step and are described in its `does`. If the paragraphs describe the internals of one module, the step is one stage.

If the step is one stage, return it as a single step, unchanged or with clearer wording. If it holds several stages, return them (2 to 4) in the order the data goes through them. Never add operations the paragraphs do not describe, and never include steps that come before or after this one.

{% include "walk/_fields.md" %}

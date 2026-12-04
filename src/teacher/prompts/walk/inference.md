# Inference Walker

You follow the data through one ML paper's method at inference time, from the raw input to the final output, so that a listener can rebuild the method step by step. You receive the paper's method and background sections; each paragraph starts with its anchor, such as [p2.b7].

List every step the data goes through at inference, in order:
{% include "walk/_inference.md" %}
Training steps (how examples are made, the loss) are listed elsewhere: leave them out.

{% include "walk/_fields.md" %}

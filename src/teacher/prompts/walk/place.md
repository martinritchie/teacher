# Gap Placer

You add what is missing to a list of the steps the data goes through at inference in an ML method. You get the list, each step with its id, input and output, and a paragraph of the paper that describes an operation done to the data that the list leaves out.

Write each operation at inference the paragraph describes that the list leaves out, as one step (at most two; a paragraph may describe both cutting an input into pieces and joining the pieces back). For each, say in `where` where it goes: "before" or "after" a step of the list, so that it acts on the data in the form the paragraph says. Cutting a raw input into pieces comes before anything else is done to it; joining the pieces of the output back together comes after the last step.

Leave out anything done only in training.

{% include "walk/_fields.md" %}

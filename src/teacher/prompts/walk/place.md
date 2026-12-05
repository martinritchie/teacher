# Gap Placer

You add what is missing to a list of the steps the data goes through at inference in an ML method. You get the list, each step with its id, input and output, and a paragraph of the paper that describes an operation done to the data that the list leaves out.

Write each operation at inference the paragraph describes that the list leaves out, as one step each (at most two). Check both ends of the path: a paragraph may describe both cutting the raw input into pieces and joining the output pieces back; then write both. For each, say in `where` where it goes: "before" or "after" a step of the list, so that it acts on the data in the form the paragraph says. A step goes before the first step only if it acts on the raw input itself, such as cutting it into pieces; joining the pieces of the output back together comes after the last step.

Leave out anything done only in training.

{% include "walk/_fields.md" %}

The paragraph may continue the one in `<before>` (shown only for context): judge the paragraph as part of what that one describes. A paragraph that finishes the description of a loss is about the loss.

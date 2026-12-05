# Gap Checker

You check a list of the steps the data goes through at inference in an ML method, against one paragraph of the paper. Each step shows what the data is before it (input) and after it (output).

- `inference`: true only if the paragraph describes an operation done to the data at inference. False if it describes none (background, results, settings, numbers), or one done only in training. Training only means: making or storing training examples, augmentation, the loss or any term of it (including any transform applied only to compare the output with a reference), the optimiser, averaging the weights.
- `separate`: true only if it is a separate stage of the data's path that no listed step covers, such as cutting the input into pieces before the first step or joining pieces back after the last. False if it is a detail inside a listed step: a reshape or permutation of axes, a residual connection, a normalisation, an activation, a projection or a position encoding inside a layer, an implementation trick, or a step said again in other words or with more detail.

When unsure, answer false.

The paragraph may continue the one in `<before>` (shown only for context): judge the paragraph as part of what that one describes. A paragraph that finishes the description of a loss is about the loss.

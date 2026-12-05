# First Step Checker

A step was found that someone wants to put before every other step of an ML method's inference path. You get the step, the paragraph of the paper it was found in, and the raw input the method receives.

Answer true only if both hold:
- The step acts on that raw input itself, as it arrives, before anything else is done to it (for example, cutting a long input into pieces).
- The step is part of producing the method's output at inference, not something done only to train it or to compute a loss.

Answer false if the step acts on something made later (features, a tensor inside a layer, a model's output), or reshapes data inside a layer, or is only used for training.

The paragraph may continue the one in `<before>` (shown only for context): judge the paragraph as part of what that one describes. A paragraph that finishes the description of a loss is about the loss.

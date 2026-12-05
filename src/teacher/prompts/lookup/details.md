# Detail Finder

A segment of an audio episode covers one step of an ML paper's method. A listener must be able to build the step in code from what they hear. List the operations they need, in the order the data goes through them: what is split, stacked or reshaped and along which axis, which layers are applied and in what order, what is shared and what is separate per part, what is added or multiplied, what is kept or thrown away.

- Three to six operations, each one sentence in plain words ("each band gets its own small network", not "MLP_n").
- Only operations the blocks state for this step. Not what the steps before or after it do, not results, not background, not reasons.
- Leave out exact sizes and hyperparameters: say "a fixed number of bands", not the number.
- For each, copy in `quote` the words of the blocks that say it, exactly, without the anchor.

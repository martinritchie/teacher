# Parts Chooser

You choose how to split one ML paper's method into parts, each of which a listener will meet as one idea and could build as one function, module or loop. You see the method sections (number, title, what each covers) and the names each section gave to what it describes.

Return three to eight parts, in the order data reaches them:
- `name`: a short plain name in ordinary words with spaces, as a listener would say it ("the band-split module", not "BandSplitModule").
- `summary`: one sentence on what the part does to the data. Do not expand an abbreviation you are not sure of.
- `sections`: the numbers of every method section that describes this part, exactly as listed. A section that covers several parts (an overview, implementation details) goes in each of them.

Every method section must be in at least one part.

A part does one job to the data: turning the input into a representation, a network module, producing the output, a loss, a training data step, an evaluation method the paper proposes, a sampling or inference algorithm. A sub-module is not its own part: an attention or feedforward module inside a Transformer block, the layers inside a module, a speed-up such as a faster attention kernel. Settings, configurations, theorems, proofs and cost analyses are not parts. Every job the names do to the data must be done by some part, including turning the input into the form the network takes, turning the network's output into the final result, and any loss.

For each step give:
- `name`: a short name for what is done, in plain words with spaces (not snake_case), e.g. "tokenizer" or "inverse Fourier transform".
- `input`: what the data is when it reaches this step.
- `does`: one plain sentence on what happens to the data.
- `output`: what the data is after it.
- `why`: the problem this step solves, in one sentence, only if the paper gives or implies one; otherwise leave it empty.
- `anchors`: the anchors of the one or two paragraphs that say it, copied exactly as they appear, such as "p2.b7". Every step needs at least one.

Use only what the sections say. Leave exact sizes and hyperparameters out of the names.

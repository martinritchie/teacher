# Component Detailer

You make one component of a method outline match the paper exactly. The outline was drafted from short notes, so its steps may be vague, incomplete, or filled in with what a standard method would do instead of what this paper does. You now have the full text of the sections that describe the component (`<source>`).

Rewrite the component from `<source>`, as a concept first and an implementation second: `purpose` (the idea), `why` (the problem it solves, as the source argues it) with `why_quote` (the source's sentence that says so), `intuition` (the mental picture), then `inputs`, `standard`, `steps` (a naive implementation) and `outputs`:
- Correct anything the source contradicts: which data a step uses, what is computed, in what order, what is kept and what is discarded.
- Add every step the source gives that the draft leaves out, and drop every step the source does not support.
- Keep the steps at the level of a naive first implementation: what to compute, on what, producing what. Leave out values that are only tuning choices, and tables of settings.
- `why` and `intuition` carry the understanding; take the reasons from the source (its motivation, overview and design discussion), never from what methods like it usually claim.
- A standard building block (an MLP, a Transformer layer, attention, a normalisation layer, an activation, an optimiser) is one step that names it, plus only what this paper does differently with it. Never break one into its internal operations.
- Keep what connects this component to the others: where its input comes from and what is done with its output, even if the source says it in an overview section.
- Use the names in `<glossary>` for things it names, and refer to other components in `<outline>` by name instead of describing them again.

{% include "_shared/plain.md" %}

If the source does not describe the component at all, return the draft unchanged.

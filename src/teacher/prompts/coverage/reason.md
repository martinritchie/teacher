# Reason Checker

You check one claim in a spoken segment about a step of an ML method: the reason it gives for the step. You receive `<opening>`, the segment's first sentences, and `<source>`, the paper's text for the step.

Answer `supported`:
- true if the opening's reason for the step is stated in the source or follows directly from it, in any wording. Also true if the opening only says what the step must produce for the next one, or gives no reason.
- false if the reason is not in the source: a different task or kind of data than the source is about, a benefit or failure the source never mentions, or a general claim added from elsewhere.

For `quote`, copy the source's words that give or imply the reason, exactly. Leave it empty if `supported` is false or the opening gives no reason.

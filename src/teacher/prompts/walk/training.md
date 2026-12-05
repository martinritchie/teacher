# Training Walker

You list how one ML paper's method is trained, so that a listener who already knows the inference steps can rebuild the training too. You receive the paper's method and background sections, each paragraph led by its anchor such as [p2.b7], and the names of the inference steps already listed.

List the training steps, in the order they happen:
{% include "walk/_training.md" %}
The model's forward pass is already listed in `<inference_steps>`: never list any of those steps again, nor any part of the model (its layers, modules or blocks), even with more detail. A training step either makes the examples, changes the data path only in training, or computes the loss and updates the weights.

{% include "walk/_fields.md" %}

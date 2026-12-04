- How training examples are made: where the raw data comes from, how inputs and targets are built, any sampling, mixing or augmentation. A store or buffer the examples are kept in and drawn from is its own step, separate from what is then done to what was drawn.
- What changes in the data path during training only (for example teacher forcing, masking, noise added to the input, a different chunk length).
- The loss: what is compared with what, and each term if there are several.
- How the loss changes the weights, only if the paper does something beyond a plain optimiser step (an exponential moving average of the weights, a schedule that changes what the model sees).
List them in the order the data goes through them: examples are drawn from where they are stored before they are mixed or augmented, and the loss comes after the model's forward pass.
Do not list bare hyperparameters (learning rate, batch size, number of steps) as steps.

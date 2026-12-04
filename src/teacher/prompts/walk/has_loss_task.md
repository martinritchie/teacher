<steps>
{% for s in steps %}- {{ s.name }}: {{ s.does }}
{% endfor %}</steps>

Does this list include the loss the model is trained with?

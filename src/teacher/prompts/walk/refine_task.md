<step>
{{ step.name }}
input: {{ step.input }}
does: {{ step.does }}
output: {{ step.output }}
</step>

<paragraphs>
{% for b in blocks %}[{{ b.anchor }}] {{ b.text }}

{% endfor %}</paragraphs>

Is this one operation on the data, or several in sequence? Return the step, or its sub-steps in order.

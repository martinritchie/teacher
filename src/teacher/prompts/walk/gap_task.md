<steps>
{% for s in steps %}{{ s.id }}. {{ s.name }}
  input: {{ s.input }}
  output: {{ s.output }}
{% endfor %}</steps>

<paragraph>
[{{ block.anchor }}] {{ block.text }}
</paragraph>

Is this an operation on the data at inference, and is it a separate stage missing from the list?

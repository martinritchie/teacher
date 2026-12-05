<steps>
{% for s in steps %}{{ s.id }}. {{ s.name }}
  input: {{ s.input }}
  output: {{ s.output }}
{% endfor %}</steps>

{% if before %}<before>
[{{ before.anchor }}] {{ before.text }}
</before>

{% endif %}<paragraph>
[{{ block.anchor }}] {{ block.text }}
</paragraph>

Write the missing step and say where it goes.

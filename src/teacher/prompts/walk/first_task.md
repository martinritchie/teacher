<raw_input>
{{ raw }}
</raw_input>

{% if before %}<before>
[{{ before.anchor }}] {{ before.text }}
</before>

{% endif %}<paragraph>
[{{ block.anchor }}] {{ block.text }}
</paragraph>

<step>
{{ step.name }}
  input: {{ step.input }}
  does: {{ step.does }}
  output: {{ step.output }}
</step>

Does this step act first on the raw input, at inference?

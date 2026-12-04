<reference>
{{ name }}
input: {{ input }}
does: {{ does }}
output: {{ output }}
</reference>

<steps>
{% for s in steps %}- {{ s.id }}: {{ s.name }}
  input: {{ s.input }}
  does: {{ s.does }}
  output: {{ s.output }}
{% endfor %}</steps>

Which listed step does the same operation to the same data as the reference step?

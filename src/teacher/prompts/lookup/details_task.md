<step>
Name: {{ step.name }}
Input: {{ step.input }}
Does: {{ step.does }}
Output: {{ step.output }}
</step>

<blocks>
{% for b in blocks %}[{{ b.anchor }}] {{ b.text }}

{% endfor %}</blocks>

Which operations must the listener hear to build this step?

<step>
Name: {{ step.name }}
Input: {{ step.input }}
Does: {{ step.does }}
Output: {{ step.output }}
</step>

<blocks>
{% for b in blocks %}[{{ b.anchor }}] {{ b.text }}

{% endfor %}</blocks>
{% if problems %}
<draft>
{{ draft.terms | join("; ") }}
</draft>
{% endif %}{% include "_shared/problems.md" %}
Which terms must a segment covering this step mention?

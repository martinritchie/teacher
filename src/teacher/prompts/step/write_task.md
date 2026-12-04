<step>
Name: {{ step.name }}
Comes in: {{ step.input }}
Done: {{ step.does }}
Goes out: {{ step.output }}
Why: {{ step.why or "not given" }}
{% if step.key %}Terms to use: {{ step.key | join(", ") }}
{% endif %}</step>

<blocks>
{% for b in blocks %}<block anchor="{{ b.anchor }}">
{{ b.text }}
</block>
{% endfor %}</blocks>

<note>
The data now: {{ note.data }}
Built so far:
{% for f in note.built %}- {{ f }}
{% endfor %}</note>
{% if problems %}
<draft>
{{ draft.text }}
Fact: {{ draft.fact }}
</draft>
{% endif %}{% include "_shared/problems.md" %}
Write the segment for "{{ step.name }}" in {{ min_words }} to {{ max_words }} words, with the new note.

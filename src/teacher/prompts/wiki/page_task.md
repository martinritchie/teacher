<parts>
{% for c in parts %}- {{ c.name }}: {{ c.summary }}
{% endfor %}</parts>

<sources>
{{ sources }}
</sources>

Write the page for "{{ concept.name }}" ({{ concept.summary }}).

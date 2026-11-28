<parts>
{% for c in parts %}- {{ c.name }}: {{ c.summary }}
{% endfor %}</parts>

<covers>
{% for n in covers %}- {{ n.name }} (section {{ n.section }}): {{ n.summary }}
{% endfor %}</covers>

<sources>
{{ sources }}
</sources>

Write the page for "{{ concept.name }}" ({{ concept.summary }}).

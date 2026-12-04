<parts>
{% for c in parts %}- {{ c.name }}{% if c.inside %} (a piece of {{ c.inside }}){% endif %}: {{ c.summary }}
{% endfor %}</parts>

{% if inside %}<inside>
{{ inside }}
</inside>

{% endif %}{% if pieces %}<pieces>
{% for c in pieces %}- {{ c.name }}: {{ c.summary }}
{% endfor %}</pieces>

{% endif %}<covers>
{% for n in covers %}- {{ n.name }} (section {{ n.section }}): {{ n.summary }}
{% endfor %}</covers>

<sources>
{{ sources }}
</sources>

Write the page for "{{ concept.name }}" ({{ concept.summary }}).

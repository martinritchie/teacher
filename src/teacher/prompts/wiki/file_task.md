<parts>
{% for p in parts %}- {{ p.name }}{% if p.inside %} (a piece of {{ p.inside }}){% endif %}: {{ p.summary }}
{% endfor %}</parts>

Section {{ section }} covers "{{ name }}": {{ summary }}
{% if allow_none %}
Answer "none of these" only if it is one of these jobs and no part does it: turning the raw input into the form the network takes, turning the network's output into the final result, a loss or training objective, or preparing training data.
{% endif %}
Which part is it filed under?

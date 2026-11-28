<parts>
{% for p in parts %}- {{ p.name }}: {{ p.summary }}
{% endfor %}</parts>

Section {{ section }} names "{{ name }}": {{ summary }}

Which part does it belong to?

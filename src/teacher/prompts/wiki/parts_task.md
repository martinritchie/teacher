{% for s in sections %}## {{ s.number }} {{ s.title }}
{{ s.about }}
Names: {{ s.names | join("; ") }}

{% endfor %}Choose the parts of the method.

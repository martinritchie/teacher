{% for s in sections %}## {{ s.number }} {{ s.title }}
{{ s.about }}
Topics: {{ s.names | join("; ") }}

{% endfor %}Collate the topics into parts.

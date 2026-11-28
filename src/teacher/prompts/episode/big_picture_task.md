<heard>
{{ heard }}
</heard>

<glossary>
{% for term in glossary %}- {{ term.name }}: {{ term.meaning }}
{% endfor %}</glossary>

<components>
{% for c in components %}{% set component = c %}{% include "_shared/component.md" %}
{% endfor %}</components>
{% include "_shared/problems.md" %}
Write the big picture.

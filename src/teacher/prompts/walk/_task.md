<sources>
{{ sources }}
</sources>
{% if after %}
<inference_steps>
{% for name in after %}- {{ name }}
{% endfor %}</inference_steps>
{% endif %}{% if draft %}
<draft>
{% for s in draft.steps %}- {{ s.name }}: {{ s.does }} [{{ s.anchors | join(", ") }}]
{% endfor %}</draft>
{% endif %}{% include "_shared/problems.md" %}

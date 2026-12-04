<component>
Name: {{ component.name }}
{% if component.inside %}A piece of: {{ component.inside }}
{% endif %}{% if component.purpose %}Purpose: {{ component.purpose }}
{% endif %}{% if component.why %}Why: {{ component.why }}
{% endif %}{% if component.intuition %}Intuition: {{ component.intuition }}
{% endif %}{% if component.inputs %}Inputs: {{ component.inputs }}
{% endif %}{% if component.standard %}Standard pieces (name each in a phrase, never explain its insides): {{ component.standard | join("; ") }}
{% endif %}Naive implementation:
{% for s in component.steps %}{{ loop.index }}. {{ s }}
{% endfor %}{% if component.outputs %}Outputs: {{ component.outputs }}
{% endif %}</component>

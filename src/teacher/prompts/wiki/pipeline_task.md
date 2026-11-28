{% for p in pages %}<part name="{{ p.name }}">
What: {{ p.what }}
Inputs: {{ p.inputs }}
Outputs: {{ p.outputs }}
Hands to: {{ p.hands_to | join(", ") }}
</part>
{% endfor %}
Order the parts as data flows through them.

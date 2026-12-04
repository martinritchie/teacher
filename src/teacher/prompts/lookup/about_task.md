<step>
{{ step.name }}: {{ step.does }}
Input: {{ step.input }}
Output: {{ step.output }}
</step>
{% if before %}
The paragraph is an equation. The text before it reads:
<before>
{{ before }}
</before>
{% endif %}
<paragraph anchor="{{ block.anchor }}" section="{{ title }}">
{{ block.text }}
</paragraph>

Would the writer of the segment on {{ step.name }} need this paragraph to explain how the step works or why it exists?

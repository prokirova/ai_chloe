"""Example plugin with no access to application state."""


def register(registry):
    registry.register(
        "word_count",
        "Count words in a line of text.",
        {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        lambda args: {"words": len(args["text"].split())},
        source="plugin:words",
    )

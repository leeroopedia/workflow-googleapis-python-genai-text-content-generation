#!/usr/bin/env python3
"""Content builder example.

Demonstrates using the ContentBuilder to construct multi-part prompts
with structured Content objects.

Before running:
    export GOOGLE_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.content.content_builder import ContentBuilder
from src.generation.generator import TextGenerator


def main() -> None:
    client = create_client()
    generator = TextGenerator(client, model="gemini-2.0-flash")

    # Build multi-part content
    builder = ContentBuilder()
    builder.add_text("Consider the following text:")
    builder.add_text(
        "Artificial intelligence has made remarkable progress in recent years. "
        "Large language models can now write code, analyze data, and engage in "
        "complex reasoning tasks."
    )
    builder.add_text("Summarize the above in one sentence.")

    contents = builder.build()
    response = generator.generate(contents)
    print(response.text)


if __name__ == "__main__":
    main()

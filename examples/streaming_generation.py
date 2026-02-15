#!/usr/bin/env python3
"""Streaming text generation example.

Demonstrates real-time streaming output, useful for chat UIs or CLIs
where you want to display text as it is generated.

Before running:
    export GOOGLE_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.generation.generator import TextGenerator
from src.generation.stream_handler import StreamHandler


def main() -> None:
    client = create_client()
    generator = TextGenerator(client, model="gemini-2.0-flash")

    print("Streaming response:\n")
    chunks = generator.generate_stream("Write a short story about a robot learning to paint.")
    full_text = StreamHandler.print_stream(chunks)

    print(f"\n--- Total length: {len(full_text)} characters ---")


if __name__ == "__main__":
    main()

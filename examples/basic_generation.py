#!/usr/bin/env python3
"""Basic text generation example.

Demonstrates the simplest way to generate text with the GenAI SDK.

Before running:
    export GOOGLE_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.generation.generator import TextGenerator


def main() -> None:
    # 1. Initialize client (reads GOOGLE_API_KEY from environment)
    client = create_client()

    # 2. Create a generator for a specific model
    generator = TextGenerator(client, model="gemini-2.0-flash")

    # 3. Generate with a simple string prompt
    response = generator.generate("What are the three laws of thermodynamics?")

    # 4. Print the result
    print(response.text)

    # 5. Inspect token usage
    if response.usage_metadata:
        print(f"\n--- Token Usage ---")
        print(f"Prompt tokens:    {response.usage_metadata.prompt_token_count}")
        print(f"Response tokens:  {response.usage_metadata.candidates_token_count}")
        print(f"Total tokens:     {response.usage_metadata.total_token_count}")


if __name__ == "__main__":
    main()

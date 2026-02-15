#!/usr/bin/env python3
"""Configured generation example.

Demonstrates using generation parameters such as temperature, system
instruction, and structured JSON output.

Before running:
    export GOOGLE_API_KEY="your-api-key"
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.config.generation_config import GenerationConfig
from src.generation.generator import TextGenerator


def main() -> None:
    client = create_client()
    generator = TextGenerator(client, model="gemini-2.0-flash")

    # --- Example 1: Low temperature for deterministic output ---
    print("=== Deterministic Output (temperature=0.0) ===\n")
    config = GenerationConfig(temperature=0.0)
    response = generator.generate("What is 2 + 2?", config=config)
    print(response.text)

    # --- Example 2: System instruction ---
    print("\n=== With System Instruction ===\n")
    config = GenerationConfig(
        system_instruction="You are a concise technical writer. Respond in exactly 2 sentences.",
        temperature=0.7,
    )
    response = generator.generate("Explain what an API is.", config=config)
    print(response.text)

    # --- Example 3: JSON structured output ---
    print("\n=== Structured JSON Output ===\n")
    config = GenerationConfig(
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "population": {"type": "integer"},
                "country": {"type": "string"},
            },
            "required": ["name", "population", "country"],
        },
        temperature=0.0,
    )
    response = generator.generate(
        "Give me information about Tokyo.", config=config
    )
    parsed = json.loads(response.text)
    print(json.dumps(parsed, indent=2))

    # --- Example 4: Load config from YAML ---
    print("\n=== Config from YAML ===\n")
    yaml_config = GenerationConfig.from_yaml("config/default.yaml")
    response = generator.generate("Name three programming languages.", config=yaml_config)
    print(response.text)


if __name__ == "__main__":
    main()

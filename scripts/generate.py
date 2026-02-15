#!/usr/bin/env python3
"""Generate text content using a Gemini model.

Usage:
    # Simple prompt (uses GOOGLE_API_KEY env var)
    python scripts/generate.py "What is the capital of France?"

    # With a config file
    python scripts/generate.py "Explain quantum computing" --config config/default.yaml

    # Streaming output
    python scripts/generate.py "Write a haiku about coding" --stream

    # Custom model and parameters
    python scripts/generate.py "Summarize this" --model gemini-2.0-flash --temperature 0.5

    # With a system instruction
    python scripts/generate.py "Hello" --system-instruction "You are a pirate. Respond in pirate speak."
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.config.generation_config import GenerationConfig
from src.generation.generator import TextGenerator
from src.generation.stream_handler import StreamHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", help="The text prompt to send to the model")
    parser.add_argument(
        "--model",
        default="gemini-2.0-flash",
        help="Gemini model ID (default: gemini-2.0-flash)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML configuration file",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming output",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--system-instruction", type=str, default=None)
    parser.add_argument(
        "--api-key",
        default=None,
        help="Google API key (or set GOOGLE_API_KEY env var)",
    )
    parser.add_argument(
        "--vertexai",
        action="store_true",
        help="Use Vertex AI endpoints",
    )
    parser.add_argument("--project", default=None, help="GCP project ID (Vertex AI)")
    parser.add_argument("--location", default=None, help="GCP location (Vertex AI)")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress log messages; only print the generated text",
    )

    args = parser.parse_args()

    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    # --- Build configuration ---
    if args.config:
        gen_config = GenerationConfig.from_yaml(args.config)
    else:
        gen_config = GenerationConfig()

    # CLI overrides take precedence
    if args.temperature is not None:
        gen_config.temperature = args.temperature
    if args.top_p is not None:
        gen_config.top_p = args.top_p
    if args.top_k is not None:
        gen_config.top_k = args.top_k
    if args.max_output_tokens is not None:
        gen_config.max_output_tokens = args.max_output_tokens
    if args.system_instruction is not None:
        gen_config.system_instruction = args.system_instruction

    # --- Create client ---
    client = create_client(
        api_key=args.api_key,
        vertexai=args.vertexai,
        project=args.project,
        location=args.location,
    )

    # --- Generate ---
    generator = TextGenerator(client, model=args.model)

    if args.stream:
        logger.info("Streaming response...")
        chunks = generator.generate_stream(args.prompt, config=gen_config)
        StreamHandler.print_stream(chunks)
    else:
        response = generator.generate(args.prompt, config=gen_config)
        print(response.text)


if __name__ == "__main__":
    main()

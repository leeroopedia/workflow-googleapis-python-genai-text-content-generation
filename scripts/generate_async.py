#!/usr/bin/env python3
"""Async text generation using a Gemini model.

Usage:
    python scripts/generate_async.py "Explain photosynthesis"
    python scripts/generate_async.py "Write a poem" --stream
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.client_factory import create_client
from src.config.generation_config import GenerationConfig
from src.generation.generator import TextGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def run(args: argparse.Namespace) -> None:
    gen_config = GenerationConfig()
    if args.temperature is not None:
        gen_config.temperature = args.temperature
    if args.system_instruction is not None:
        gen_config.system_instruction = args.system_instruction

    client = create_client(api_key=args.api_key, vertexai=args.vertexai)
    generator = TextGenerator(client, model=args.model)

    if args.stream:
        logger.info("Async streaming response...")
        async for chunk in generator.agenerate_stream(args.prompt, config=gen_config):
            if chunk.text:
                print(chunk.text, end="", flush=True)
        print()
    else:
        response = await generator.agenerate(args.prompt, config=gen_config)
        print(response.text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", help="The text prompt")
    parser.add_argument("--model", default="gemini-2.0-flash")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--system-instruction", type=str, default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--vertexai", action="store_true")

    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

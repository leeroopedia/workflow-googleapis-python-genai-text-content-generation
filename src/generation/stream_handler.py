"""Utilities for handling streamed generation responses.

Provides helpers for collecting streamed chunks into a single text result
and for printing chunks to the console in real time.
"""

import logging
import sys
from typing import Iterator, Optional

from google.genai import types

logger = logging.getLogger(__name__)


class StreamHandler:
    """Processes streamed ``GenerateContentResponse`` chunks.

    Example::

        for chunk in generator.generate_stream("Tell me a story"):
            StreamHandler.print_chunk(chunk)

        # Or collect all chunks at once:
        chunks = generator.generate_stream("Tell me a story")
        full_text = StreamHandler.collect(chunks)
    """

    @staticmethod
    def collect(chunks: Iterator[types.GenerateContentResponse]) -> str:
        """Concatenate all text from streamed response chunks.

        Args:
            chunks: An iterator of ``GenerateContentResponse`` chunks.

        Returns:
            The full generated text.
        """
        parts: list[str] = []
        for chunk in chunks:
            text = chunk.text
            if text:
                parts.append(text)
        result = "".join(parts)
        logger.debug("Collected streamed response (%d chars)", len(result))
        return result

    @staticmethod
    def print_chunk(
        chunk: types.GenerateContentResponse,
        end: str = "",
        flush: bool = True,
    ) -> Optional[str]:
        """Print a single streamed chunk to stdout.

        Args:
            chunk: A single ``GenerateContentResponse`` chunk.
            end: String appended after the chunk text (default: no newline).
            flush: Whether to flush stdout immediately.

        Returns:
            The chunk's text content, or ``None`` if the chunk has no text.
        """
        text = chunk.text
        if text:
            print(text, end=end, flush=flush)
            return text
        return None

    @staticmethod
    def print_stream(
        chunks: Iterator[types.GenerateContentResponse],
    ) -> str:
        """Print all streamed chunks in real time and return the full text.

        Args:
            chunks: An iterator of ``GenerateContentResponse`` chunks.

        Returns:
            The full generated text.
        """
        parts: list[str] = []
        for chunk in chunks:
            text = chunk.text
            if text:
                print(text, end="", flush=True)
                parts.append(text)
        print()  # Final newline
        return "".join(parts)

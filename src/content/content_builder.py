"""Utilities for preparing content inputs for the GenAI generate_content API.

The Google GenAI SDK accepts many content formats (plain strings, Part objects,
Content objects, lists of Content objects). This module provides a builder that
makes it easy to construct properly structured content while keeping user code
clean.
"""

import logging
from typing import Optional, Union

from google.genai import types

logger = logging.getLogger(__name__)

# Type alias matching the SDK's ContentListUnionDict
ContentInput = Union[
    str,
    list[str],
    types.Part,
    list[types.Part],
    types.Content,
    list[types.Content],
]


class ContentBuilder:
    """Builds structured content for the generate_content API.

    The builder accumulates text parts and produces the content structure
    expected by ``client.models.generate_content()``.

    Example::

        builder = ContentBuilder()
        builder.add_text("Summarize the following article:")
        builder.add_text("Google announced new Gemini models today...")
        contents = builder.build()
    """

    def __init__(self) -> None:
        self._parts: list[types.Part] = []

    def add_text(self, text: str) -> "ContentBuilder":
        """Add a text part to the content.

        Args:
            text: The text string to include.

        Returns:
            self, for method chaining.
        """
        self._parts.append(types.Part.from_text(text=text))
        logger.debug("Added text part (%d chars)", len(text))
        return self

    def build(self) -> list[types.Content]:
        """Build the final list of Content objects.

        Returns:
            A list containing a single Content object with role 'user' and
            all accumulated parts.

        Raises:
            ValueError: If no parts have been added.
        """
        if not self._parts:
            raise ValueError("Cannot build content with no parts. Add at least one text part.")
        content = types.Content(parts=self._parts, role="user")
        logger.debug("Built content with %d part(s)", len(self._parts))
        return [content]

    def reset(self) -> None:
        """Clear all accumulated parts."""
        self._parts.clear()

    @staticmethod
    def from_text(text: str) -> str:
        """Pass-through helper for simple single-string prompts.

        The SDK natively accepts a plain string as the ``contents`` argument,
        so this method simply returns the string unchanged. Use this when you
        have a single prompt and don't need the builder.

        Args:
            text: The prompt string.

        Returns:
            The same string, ready to pass to ``generate_content(contents=...)``.
        """
        return text

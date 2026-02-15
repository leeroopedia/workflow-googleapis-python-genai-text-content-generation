"""Core text generation using the Google GenAI SDK.

Provides synchronous and asynchronous generation with optional streaming,
wrapping ``client.models.generate_content`` and
``client.models.generate_content_stream``.
"""

import logging
from typing import Iterator, Optional, Union

from google import genai
from google.genai import types

from src.config.generation_config import GenerationConfig

logger = logging.getLogger(__name__)


class TextGenerator:
    """Generates text content using a Gemini model.

    Args:
        client: An initialized ``genai.Client``.
        model: Model identifier (e.g. ``'gemini-2.0-flash'``).

    Example::

        client = genai.Client(api_key="...")
        generator = TextGenerator(client, model="gemini-2.0-flash")
        response = generator.generate("What is the capital of France?")
        print(response.text)
    """

    def __init__(self, client: genai.Client, model: str = "gemini-2.0-flash") -> None:
        self._client = client
        self._model = model

    @property
    def model(self) -> str:
        """The model identifier used for generation."""
        return self._model

    def generate(
        self,
        contents: Union[str, list[types.Content]],
        config: Optional[GenerationConfig] = None,
    ) -> types.GenerateContentResponse:
        """Generate content synchronously (non-streaming).

        Args:
            contents: The input prompt string or structured Content list.
            config: Optional generation configuration.

        Returns:
            The full ``GenerateContentResponse``.
        """
        sdk_config = config.to_sdk_config() if config else None
        logger.info("Generating content with model=%s (sync, non-streaming)", self._model)

        response = self._client.models.generate_content(
            model=self._model,
            contents=contents,
            config=sdk_config,
        )

        if response.usage_metadata:
            logger.info(
                "Usage — prompt_tokens=%s, candidates_tokens=%s, total_tokens=%s",
                response.usage_metadata.prompt_token_count,
                response.usage_metadata.candidates_token_count,
                response.usage_metadata.total_token_count,
            )
        return response

    def generate_stream(
        self,
        contents: Union[str, list[types.Content]],
        config: Optional[GenerationConfig] = None,
    ) -> Iterator[types.GenerateContentResponse]:
        """Generate content synchronously with streaming.

        Yields partial response chunks as they arrive from the model.

        Args:
            contents: The input prompt string or structured Content list.
            config: Optional generation configuration.

        Yields:
            ``GenerateContentResponse`` chunks.
        """
        sdk_config = config.to_sdk_config() if config else None
        logger.info("Generating content with model=%s (sync, streaming)", self._model)

        yield from self._client.models.generate_content_stream(
            model=self._model,
            contents=contents,
            config=sdk_config,
        )

    async def agenerate(
        self,
        contents: Union[str, list[types.Content]],
        config: Optional[GenerationConfig] = None,
    ) -> types.GenerateContentResponse:
        """Generate content asynchronously (non-streaming).

        Args:
            contents: The input prompt string or structured Content list.
            config: Optional generation configuration.

        Returns:
            The full ``GenerateContentResponse``.
        """
        sdk_config = config.to_sdk_config() if config else None
        logger.info("Generating content with model=%s (async, non-streaming)", self._model)

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=contents,
            config=sdk_config,
        )

        if response.usage_metadata:
            logger.info(
                "Usage — prompt_tokens=%s, candidates_tokens=%s, total_tokens=%s",
                response.usage_metadata.prompt_token_count,
                response.usage_metadata.candidates_token_count,
                response.usage_metadata.total_token_count,
            )
        return response

    async def agenerate_stream(
        self,
        contents: Union[str, list[types.Content]],
        config: Optional[GenerationConfig] = None,
    ):
        """Generate content asynchronously with streaming.

        Args:
            contents: The input prompt string or structured Content list.
            config: Optional generation configuration.

        Yields:
            ``GenerateContentResponse`` chunks.
        """
        sdk_config = config.to_sdk_config() if config else None
        logger.info("Generating content with model=%s (async, streaming)", self._model)

        async for chunk in self._client.aio.models.generate_content_stream(
            model=self._model,
            contents=contents,
            config=sdk_config,
        ):
            yield chunk

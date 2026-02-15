"""Generation configuration wrapper.

Translates user-facing configuration into the SDK's
``types.GenerateContentConfig``.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from google.genai import types

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """User-facing configuration for text generation.

    Attributes:
        temperature: Sampling temperature (0.0 = deterministic, 2.0 = very random).
        top_p: Nucleus sampling probability mass.
        top_k: Top-k sampling token count.
        max_output_tokens: Maximum number of tokens in the response.
        candidate_count: Number of response candidates to return.
        stop_sequences: Sequences that stop generation when encountered.
        system_instruction: System-level instruction guiding model behavior.
        response_mime_type: Expected MIME type of the response
            (e.g. ``'application/json'``).
        response_schema: JSON Schema for structured output (requires
            ``response_mime_type='application/json'``).
    """

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[float] = None
    max_output_tokens: Optional[int] = None
    candidate_count: Optional[int] = None
    stop_sequences: Optional[list[str]] = None
    system_instruction: Optional[str] = None
    response_mime_type: Optional[str] = None
    response_schema: Optional[dict[str, Any]] = None

    def to_sdk_config(self) -> types.GenerateContentConfig:
        """Convert to the SDK's ``GenerateContentConfig``.

        Returns:
            A ``types.GenerateContentConfig`` instance.
        """
        kwargs: dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.top_k is not None:
            kwargs["top_k"] = self.top_k
        if self.max_output_tokens is not None:
            kwargs["max_output_tokens"] = self.max_output_tokens
        if self.candidate_count is not None:
            kwargs["candidate_count"] = self.candidate_count
        if self.stop_sequences is not None:
            kwargs["stop_sequences"] = self.stop_sequences
        if self.system_instruction is not None:
            kwargs["system_instruction"] = self.system_instruction
        if self.response_mime_type is not None:
            kwargs["response_mime_type"] = self.response_mime_type
        if self.response_schema is not None:
            kwargs["response_schema"] = self.response_schema

        return types.GenerateContentConfig(**kwargs)

    @classmethod
    def from_yaml(cls, path: str) -> "GenerationConfig":
        """Load configuration from a YAML file.

        The YAML file should contain a top-level ``generation`` key whose
        values map to ``GenerationConfig`` fields.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A ``GenerationConfig`` instance.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(config_path) as f:
            raw = yaml.safe_load(f)

        gen_section = raw.get("generation", raw)
        logger.info("Loaded generation config from %s", path)
        return cls(
            temperature=gen_section.get("temperature"),
            top_p=gen_section.get("top_p"),
            top_k=gen_section.get("top_k"),
            max_output_tokens=gen_section.get("max_output_tokens"),
            candidate_count=gen_section.get("candidate_count"),
            stop_sequences=gen_section.get("stop_sequences"),
            system_instruction=gen_section.get("system_instruction"),
            response_mime_type=gen_section.get("response_mime_type"),
            response_schema=gen_section.get("response_schema"),
        )

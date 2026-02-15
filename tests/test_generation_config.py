"""Tests for the GenerationConfig dataclass."""

import os
import tempfile
import textwrap

import pytest

from src.config.generation_config import GenerationConfig


def test_default_config_to_sdk():
    """Default config produces an SDK config with no explicit values."""
    config = GenerationConfig()
    sdk = config.to_sdk_config()
    assert sdk.temperature is None
    assert sdk.max_output_tokens is None


def test_custom_values_forwarded():
    """Explicit values are forwarded to the SDK config."""
    config = GenerationConfig(
        temperature=0.5,
        top_p=0.9,
        max_output_tokens=256,
        system_instruction="Be concise.",
    )
    sdk = config.to_sdk_config()
    assert sdk.temperature == 0.5
    assert sdk.top_p == 0.9
    assert sdk.max_output_tokens == 256
    assert sdk.system_instruction == "Be concise."


def test_from_yaml(tmp_path):
    """Config loads correctly from a YAML file."""
    yaml_content = textwrap.dedent("""\
        generation:
          temperature: 0.3
          top_k: 20
          max_output_tokens: 1024
    """)
    config_file = tmp_path / "test_config.yaml"
    config_file.write_text(yaml_content)

    config = GenerationConfig.from_yaml(str(config_file))
    assert config.temperature == 0.3
    assert config.top_k == 20
    assert config.max_output_tokens == 1024
    assert config.top_p is None  # not set in YAML


def test_from_yaml_file_not_found():
    """Loading from a non-existent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        GenerationConfig.from_yaml("/nonexistent/config.yaml")

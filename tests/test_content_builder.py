"""Tests for the ContentBuilder."""

import pytest

from src.content.content_builder import ContentBuilder


def test_build_single_text():
    """Building with one text part produces a single Content with role 'user'."""
    builder = ContentBuilder()
    builder.add_text("Hello world")
    contents = builder.build()

    assert len(contents) == 1
    assert contents[0].role == "user"
    assert len(contents[0].parts) == 1


def test_build_multiple_texts():
    """Multiple text parts are combined into one Content object."""
    builder = ContentBuilder()
    builder.add_text("Part one")
    builder.add_text("Part two")
    builder.add_text("Part three")
    contents = builder.build()

    assert len(contents) == 1
    assert len(contents[0].parts) == 3


def test_build_empty_raises():
    """Building with no parts raises ValueError."""
    builder = ContentBuilder()
    with pytest.raises(ValueError, match="no parts"):
        builder.build()


def test_reset_clears_parts():
    """Reset empties the builder."""
    builder = ContentBuilder()
    builder.add_text("test")
    builder.reset()
    with pytest.raises(ValueError):
        builder.build()


def test_chaining():
    """add_text returns self for chaining."""
    builder = ContentBuilder()
    result = builder.add_text("a").add_text("b")
    assert result is builder
    assert len(builder.build()[0].parts) == 2


def test_from_text_passthrough():
    """from_text returns the string unchanged."""
    assert ContentBuilder.from_text("hello") == "hello"

from unittest.mock import AsyncMock

import pytest

from iterLM.models import GenerationResult
from iterLM.refiner import Refiner


@pytest.mark.asyncio
async def test_refine_keeps_prefix_and_regenerates():
    mock_generator = AsyncMock()
    mock_generator.generate_from_prefix.return_value = GenerationResult(
        text="hello beautiful world",
    )

    refiner = Refiner(mock_generator)
    messages = [{"role": "user", "content": "say something"}]
    result = await refiner.refine(
        text="hello ugly world",
        error_char_position=6,
        messages=messages,
    )

    assert isinstance(result, GenerationResult)
    mock_generator.generate_from_prefix.assert_called_once_with(
        messages=messages,
        prefix="hello ",
        overrides=None,
    )


@pytest.mark.asyncio
async def test_refine_error_at_zero_passes_empty_prefix():
    mock_generator = AsyncMock()
    mock_generator.generate_from_prefix.return_value = GenerationResult(
        text="new text",
    )

    refiner = Refiner(mock_generator)
    messages = [{"role": "user", "content": "test"}]
    await refiner.refine(text="old text", error_char_position=0, messages=messages)

    mock_generator.generate_from_prefix.assert_called_once_with(
        messages=messages,
        prefix="",
        overrides=None,
    )


@pytest.mark.asyncio
async def test_refine_error_beyond_length_returns_full_prefix():
    mock_generator = AsyncMock()
    mock_generator.generate_from_prefix.return_value = GenerationResult(
        text="regen",
    )

    refiner = Refiner(mock_generator)
    messages = [{"role": "user", "content": "test"}]
    await refiner.refine(text="short", error_char_position=99, messages=messages)

    mock_generator.generate_from_prefix.assert_called_once_with(
        messages=messages,
        prefix="short",
        overrides=None,
    )


@pytest.mark.asyncio
async def test_refine_passes_overrides():
    mock_generator = AsyncMock()
    mock_generator.generate_from_prefix.return_value = GenerationResult(text="out")

    refiner = Refiner(mock_generator)
    messages = [{"role": "user", "content": "test"}]
    overrides = {"temperature": 0.2, "max_tokens": 50}
    await refiner.refine(
        text="some text", error_char_position=5,
        messages=messages, overrides=overrides,
    )

    call_kwargs = mock_generator.generate_from_prefix.call_args.kwargs
    assert call_kwargs["overrides"] == overrides

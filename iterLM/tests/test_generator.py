from unittest.mock import AsyncMock

import pytest

from iterLM.client import BackendClient
from iterLM.generator import Generator
from iterLM.models import GenerationResult


@pytest.fixture
def mock_client():
    client = AsyncMock(spec=BackendClient)
    client.chat_completion.return_value = "generated text"
    client.chat_completion_with_prefix.return_value = "prefix continued"
    return client


@pytest.fixture
def config():
    return {
        "generation": {"max_tokens": 100, "temperature": 0.7, "top_p": 0.9},
    }


@pytest.mark.asyncio
async def test_generate_returns_result(mock_client, config):
    gen = Generator(mock_client, config)
    result = await gen.generate(
        messages=[{"role": "user", "content": "hello"}],
    )
    assert isinstance(result, GenerationResult)
    assert result.text == "generated text"
    assert result.token_ids is None
    mock_client.chat_completion.assert_called_once()


@pytest.mark.asyncio
async def test_generate_passes_overrides(mock_client, config):
    gen = Generator(mock_client, config)
    await gen.generate(
        messages=[{"role": "user", "content": "hello"}],
        overrides={"temperature": 0.0, "max_tokens": 50},
    )
    call_kwargs = mock_client.chat_completion.call_args
    assert call_kwargs.kwargs["temperature"] == 0.0
    assert call_kwargs.kwargs["max_tokens"] == 50


@pytest.mark.asyncio
async def test_generate_from_prefix(mock_client, config):
    gen = Generator(mock_client, config)
    messages = [{"role": "user", "content": "hello"}]
    result = await gen.generate_from_prefix(
        messages=messages,
        prefix="partial response",
    )
    assert isinstance(result, GenerationResult)
    assert result.text == "prefix continued"
    mock_client.chat_completion_with_prefix.assert_called_once()
    call_kwargs = mock_client.chat_completion_with_prefix.call_args
    assert call_kwargs.kwargs["prefix"] == "partial response"
    assert call_kwargs.kwargs["messages"] == messages

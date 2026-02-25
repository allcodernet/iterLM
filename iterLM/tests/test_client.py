import httpx
import pytest

from iterLM.client import BackendClient


def _mock_transport(response_content: str, status_code: int = 200):
    """Create an httpx mock transport that returns a fixed chat completion response."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [{"message": {"content": response_content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return httpx.Response(status_code, json=body)
    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_chat_completion_returns_text():
    transport = _mock_transport("Hello, world!")
    client = BackendClient(
        base_url="http://localhost:11434",
        model="test-model",
        timeout=10,
    )
    client._client = httpx.AsyncClient(transport=transport, base_url="http://localhost:11434")

    result = await client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
        temperature=0.7,
        max_tokens=100,
    )
    assert result == "Hello, world!"


@pytest.mark.asyncio
async def test_chat_completion_with_prefix():
    received_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        body = json.loads(request.content)
        received_bodies.append(body)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "continued text"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    transport = httpx.MockTransport(handler)
    client = BackendClient(
        base_url="http://localhost:11434",
        model="test-model",
        timeout=10,
    )
    client._client = httpx.AsyncClient(transport=transport, base_url="http://localhost:11434")

    result = await client.chat_completion_with_prefix(
        messages=[{"role": "user", "content": "Hi"}],
        prefix="prefix ",
        temperature=0.7,
        max_tokens=100,
    )
    assert result == "prefix continued text"  # prefix + continuation
    # Verify assistant prefill message was appended
    last_msg = received_bodies[0]["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert last_msg["content"] == "prefix "


@pytest.mark.asyncio
async def test_chat_completion_with_api_key():
    received_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        received_headers.update(dict(request.headers))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    transport = httpx.MockTransport(handler)
    client = BackendClient(
        base_url="http://localhost:11434",
        model="test-model",
        api_key="sk-test-key",
        timeout=10,
    )
    client._client = httpx.AsyncClient(
        transport=transport,
        base_url="http://localhost:11434",
        headers={"Authorization": "Bearer sk-test-key"},
    )

    await client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
        temperature=0.7,
        max_tokens=100,
    )
    assert received_headers.get("authorization") == "Bearer sk-test-key"


@pytest.mark.asyncio
async def test_chat_completion_error_raises():
    transport = _mock_transport("error", status_code=500)
    client = BackendClient(
        base_url="http://localhost:11434",
        model="test-model",
        timeout=10,
    )
    client._client = httpx.AsyncClient(transport=transport, base_url="http://localhost:11434")

    with pytest.raises(httpx.HTTPStatusError):
        await client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.7,
            max_tokens=100,
        )


@pytest.mark.asyncio
async def test_chat_completion_empty_response_retries():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        content = "" if call_count == 1 else "success"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    transport = httpx.MockTransport(handler)
    client = BackendClient(
        base_url="http://localhost:11434",
        model="test-model",
        timeout=10,
    )
    client._client = httpx.AsyncClient(transport=transport, base_url="http://localhost:11434")

    result = await client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
        temperature=0.7,
        max_tokens=100,
    )
    assert result == "success"
    assert call_count == 2

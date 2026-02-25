"""HTTP client for OpenAI-compatible LLM backends."""

import logging

import httpx

logger = logging.getLogger(__name__)


class BackendClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: int = 120,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
        )

    async def chat_completion(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
    ) -> str:
        """Send a chat completion request and return the response text.

        Retries once on empty response.
        """
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": False,
        }

        for attempt in range(2):
            response = await self._client.post("/v1/chat/completions", json=body)
            response.raise_for_status()

            data = response.json()
            text = data["choices"][0]["message"]["content"]
            if text:
                return text
            logger.warning("Empty response on attempt %d, retrying", attempt)

        raise RuntimeError("Backend returned empty response after 2 attempts")

    async def chat_completion_with_prefix(
        self,
        messages: list[dict],
        prefix: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.9,
    ) -> str:
        """Continue generation from a prefix via assistant prefill.

        Appends a partial assistant message so the backend continues from the prefix.
        Returns prefix + continuation (the full text).
        """
        prefilled = list(messages) + [{"role": "assistant", "content": prefix}]
        response = await self.chat_completion(
            messages=prefilled,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        # Some backends echo the prefix in the response, some return only the continuation.
        if response.startswith(prefix):
            return response
        return prefix + response

    async def close(self):
        await self._client.aclose()

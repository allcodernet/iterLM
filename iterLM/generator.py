"""Text generation via OpenAI-compatible backend API."""

import logging

from iterLM.client import BackendClient
from iterLM.models import GenerationResult

logger = logging.getLogger(__name__)


class Generator:
    def __init__(self, client: BackendClient, config: dict):
        self._client = client
        self._config = config["generation"]

    async def generate(
        self,
        messages: list[dict],
        overrides: dict | None = None,
    ) -> GenerationResult:
        """Generate a response from the backend."""
        kwargs = {
            "temperature": self._config["temperature"],
            "max_tokens": self._config["max_tokens"],
            "top_p": self._config["top_p"],
        }
        if overrides:
            kwargs.update(overrides)

        text = await self._client.chat_completion(messages=messages, **kwargs)
        logger.info("Generated: %s", text[:80])
        return GenerationResult(text=text)

    async def generate_from_prefix(
        self,
        messages: list[dict],
        prefix: str,
        overrides: dict | None = None,
    ) -> GenerationResult:
        """Continue generation from a prefix via assistant prefill."""
        kwargs = {
            "temperature": self._config["temperature"],
            "max_tokens": self._config["max_tokens"],
            "top_p": self._config["top_p"],
        }
        if overrides:
            kwargs.update(overrides)

        full_text = await self._client.chat_completion_with_prefix(
            messages=messages, prefix=prefix, **kwargs,
        )
        logger.info("Generated from prefix (%d chars): %s", len(prefix), full_text[:80])
        return GenerationResult(text=full_text)

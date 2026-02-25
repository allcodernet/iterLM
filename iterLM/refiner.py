import logging

from iterLM.generator import Generator
from iterLM.models import GenerationResult

logger = logging.getLogger(__name__)


class Refiner:
    def __init__(self, generator: Generator):
        self._generator = generator

    async def refine(
        self,
        text: str,
        error_char_position: int,
        messages: list[dict],
        overrides: dict | None = None,
    ) -> GenerationResult:
        clamped = max(0, min(error_char_position, len(text)))
        prefix_text = text[:clamped]
        logger.info(
            "Refining: keeping %d/%d chars (error at char %d)",
            len(prefix_text), len(text), error_char_position,
        )
        return await self._generator.generate_from_prefix(
            messages=messages, prefix=prefix_text, overrides=overrides,
        )

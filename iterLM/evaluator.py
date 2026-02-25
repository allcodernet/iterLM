import logging
import re

from iterLM.models import EvaluationResult

logger = logging.getLogger(__name__)

_ERROR_PATTERN = re.compile(r"ERROR:\s*(\d+)", re.IGNORECASE)
_NONE_PATTERN = re.compile(r"\bNONE\b", re.IGNORECASE)


def format_numbered_words(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Split text into words and return a numbered list + word-to-char-position mapping.

    Returns:
        A tuple of (numbered_list_string, word_spans) where word_spans is a list
        of (start, end) character positions in the original text for each word.
        Word indices in the numbered list are 1-based.
    """
    spans: list[tuple[int, int]] = []
    lines: list[str] = []
    word_num = 0

    i = 0
    while i < len(text):
        # skip whitespace
        if text[i].isspace():
            i += 1
            continue
        # found start of a word
        start = i
        while i < len(text) and not text[i].isspace():
            i += 1
        end = i
        word_num += 1
        word = text[start:end]
        spans.append((start, end))
        lines.append(f"{word_num}: {word}")

    return "\n".join(lines), spans


def parse_evaluation_response(
    response: str,
    word_spans: list[tuple[int, int]] | None = None,
) -> EvaluationResult:
    """Parse model response into an EvaluationResult.

    If word_spans is provided, also computes error_char_position from the word index.
    """
    response = response.strip()

    if _NONE_PATTERN.search(response):
        return EvaluationResult(has_error=False)

    match = _ERROR_PATTERN.search(response)
    if match:
        index = int(match.group(1))
        char_pos = None
        if word_spans and 1 <= index <= len(word_spans):
            char_pos = word_spans[index - 1][0]  # index is 1-based
        return EvaluationResult(
            has_error=True,
            error_index=index,
            error_char_position=char_pos,
            explanation=response,
        )

    logger.warning("Could not parse evaluation response: %s", response)
    return EvaluationResult(has_error=False)


class Evaluator:
    def __init__(self, client, config: dict):
        self._client = client
        self._eval_config = config["evaluation"]
        self._prompt_template = self._eval_config["prompt_template"]

    async def evaluate(self, generated_text: str) -> EvaluationResult:
        numbered_words, word_spans = format_numbered_words(generated_text)
        eval_prompt = self._prompt_template.format(
            numbered_words=numbered_words,
            generated_text=generated_text,
        )

        response_text = await self._client.chat_completion(
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=self._eval_config["temperature"],
            max_tokens=self._eval_config["max_tokens"],
        )
        logger.debug("Evaluation response: %s", response_text)

        return parse_evaluation_response(response_text, word_spans)

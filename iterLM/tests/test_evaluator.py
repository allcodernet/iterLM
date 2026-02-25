from unittest.mock import AsyncMock

import pytest

from iterLM.client import BackendClient
from iterLM.evaluator import Evaluator, format_numbered_words, parse_evaluation_response
from iterLM.models import EvaluationResult


def test_format_numbered_words_basic():
    numbered, spans = format_numbered_words("The quick brown")
    assert numbered == "1: The\n2: quick\n3: brown"
    assert spans == [(0, 3), (4, 9), (10, 15)]


def test_format_numbered_words_extra_whitespace():
    numbered, spans = format_numbered_words("  hello   world  ")
    assert numbered == "1: hello\n2: world"
    assert spans == [(2, 7), (10, 15)]


def test_format_numbered_words_empty():
    numbered, spans = format_numbered_words("")
    assert numbered == ""
    assert spans == []


def test_format_numbered_words_single_word():
    numbered, spans = format_numbered_words("hello")
    assert numbered == "1: hello"
    assert spans == [(0, 5)]


def test_parse_error_response():
    result = parse_evaluation_response("ERROR:5")
    assert result.has_error is True
    assert result.error_index == 5


def test_parse_error_with_word_spans():
    spans = [(0, 3), (4, 9), (10, 15)]  # "The quick brown"
    result = parse_evaluation_response("ERROR:2", word_spans=spans)
    assert result.has_error is True
    assert result.error_index == 2
    assert result.error_char_position == 4  # start of "quick"


def test_parse_error_with_out_of_range_index():
    spans = [(0, 3), (4, 9)]
    result = parse_evaluation_response("ERROR:99", word_spans=spans)
    assert result.has_error is True
    assert result.error_index == 99
    assert result.error_char_position is None  # out of range


def test_parse_none_response():
    result = parse_evaluation_response("NONE")
    assert result.has_error is False
    assert result.error_index is None


def test_parse_none_case_insensitive():
    result = parse_evaluation_response("none")
    assert result.has_error is False


def test_parse_error_with_whitespace():
    result = parse_evaluation_response("  ERROR: 12  ")
    assert result.has_error is True
    assert result.error_index == 12


def test_parse_error_in_longer_text():
    result = parse_evaluation_response("The issue is at ERROR:7 because the word is wrong")
    assert result.has_error is True
    assert result.error_index == 7


def test_parse_unparseable_returns_no_error():
    result = parse_evaluation_response("I think the text looks fine overall")
    assert result.has_error is False
    assert result.error_index is None


@pytest.mark.asyncio
async def test_evaluator_calls_backend():
    mock_client = AsyncMock(spec=BackendClient)
    mock_client.chat_completion.return_value = "ERROR:2"

    config = {
        "evaluation": {
            "prompt_template": "Check this:\n{numbered_words}",
            "max_tokens": 50,
            "temperature": 0.1,
        },
    }

    evaluator = Evaluator(mock_client, config)
    result = await evaluator.evaluate("some generated text")

    assert isinstance(result, EvaluationResult)
    assert result.has_error is True
    assert result.error_index == 2
    assert result.error_char_position == 5  # "some " -> "generated" starts at 5
    mock_client.chat_completion.assert_called_once()

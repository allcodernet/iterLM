from unittest.mock import AsyncMock

import pytest

from iterLM.config import DEFAULT_CONFIG
from iterLM.models import GenerationResult, EvaluationResult, PipelineResult
from iterLM.pipeline import Pipeline


@pytest.fixture
def config():
    return {
        **DEFAULT_CONFIG,
        "refinement": {"max_iterations": 3, "stop_on_no_error": True},
        "metrics": {"enabled": False, "log_file": "test.jsonl"},
    }


@pytest.fixture
def mock_client():
    return AsyncMock()


@pytest.mark.asyncio
async def test_pipeline_converges_immediately(mock_client, config):
    pipeline = Pipeline(mock_client, config)

    gen_result = GenerationResult(text="good text")
    eval_result = EvaluationResult(has_error=False)

    pipeline._generator = AsyncMock()
    pipeline._generator.generate.return_value = gen_result
    pipeline._evaluator = AsyncMock()
    pipeline._evaluator.evaluate.return_value = eval_result

    messages = [{"role": "user", "content": "test"}]
    result = await pipeline.run(messages)

    assert isinstance(result, PipelineResult)
    assert result.final_text == "good text"
    assert len(result.iterations) == 1


@pytest.mark.asyncio
async def test_pipeline_refines_on_error(mock_client, config):
    pipeline = Pipeline(mock_client, config)

    gen1 = GenerationResult(text="bad text")
    gen2 = GenerationResult(text="good text")

    eval_error = EvaluationResult(has_error=True, error_index=2, error_char_position=4)
    eval_ok = EvaluationResult(has_error=False)

    pipeline._generator = AsyncMock()
    pipeline._generator.generate.return_value = gen1

    pipeline._refiner = AsyncMock()
    pipeline._refiner.refine.return_value = gen2

    pipeline._evaluator = AsyncMock()
    pipeline._evaluator.evaluate.side_effect = [eval_error, eval_ok]

    messages = [{"role": "user", "content": "test"}]
    result = await pipeline.run(messages)

    assert result.final_text == "good text"
    assert len(result.iterations) == 2
    pipeline._refiner.refine.assert_called_once()


@pytest.mark.asyncio
async def test_pipeline_stops_at_max_iterations(mock_client, config):
    config["refinement"]["max_iterations"] = 2
    pipeline = Pipeline(mock_client, config)

    gen = GenerationResult(text="text")
    eval_error = EvaluationResult(has_error=True, error_index=1, error_char_position=0)

    pipeline._generator = AsyncMock()
    pipeline._generator.generate.return_value = gen
    pipeline._refiner = AsyncMock()
    pipeline._refiner.refine.return_value = gen
    pipeline._evaluator = AsyncMock()
    pipeline._evaluator.evaluate.return_value = eval_error

    messages = [{"role": "user", "content": "test"}]
    result = await pipeline.run(messages)

    assert len(result.iterations) == 2
    assert result.metrics["converged"] is False


@pytest.mark.asyncio
async def test_pipeline_calls_on_iteration_callback(mock_client, config):
    pipeline = Pipeline(mock_client, config)

    gen_result = GenerationResult(text="text")
    eval_result = EvaluationResult(has_error=False)

    pipeline._generator = AsyncMock()
    pipeline._generator.generate.return_value = gen_result
    pipeline._evaluator = AsyncMock()
    pipeline._evaluator.evaluate.return_value = eval_result

    callback_calls = []
    pipeline.on_iteration = lambda info: callback_calls.append(info)

    messages = [{"role": "user", "content": "test"}]
    await pipeline.run(messages)

    assert len(callback_calls) == 1
    assert callback_calls[0].generation.text == "text"

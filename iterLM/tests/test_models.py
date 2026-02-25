from iterLM.models import GenerationResult, EvaluationResult, IterationInfo, PipelineResult


def test_generation_result_creation():
    result = GenerationResult(text="hello world", token_ids=[1, 2, 3])
    assert result.text == "hello world"
    assert result.token_ids == [1, 2, 3]


def test_generation_result_without_token_ids():
    result = GenerationResult(text="hello world")
    assert result.text == "hello world"
    assert result.token_ids is None


def test_evaluation_result_no_error():
    result = EvaluationResult(has_error=False)
    assert not result.has_error
    assert result.error_index is None
    assert result.error_char_position is None
    assert result.explanation == ""


def test_evaluation_result_with_error():
    result = EvaluationResult(has_error=True, error_index=5, error_char_position=20, explanation="wrong word")
    assert result.has_error
    assert result.error_index == 5
    assert result.error_char_position == 20


def test_iteration_info():
    gen = GenerationResult(text="hello")
    ev = EvaluationResult(has_error=True, error_index=1)
    info = IterationInfo(iteration=0, generation=gen, evaluation=ev)
    assert info.iteration == 0


def test_pipeline_result():
    result = PipelineResult(final_text="done", iterations=[], metrics={})
    assert result.final_text == "done"

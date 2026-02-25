from dataclasses import dataclass, field


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int] | None = None


@dataclass
class EvaluationResult:
    has_error: bool
    error_index: int | None = None  # 1-based word index from numbered list
    error_char_position: int | None = None  # character position in original text
    explanation: str = ""


@dataclass
class IterationInfo:
    iteration: int
    generation: GenerationResult
    evaluation: EvaluationResult | None = None


@dataclass
class PipelineResult:
    final_text: str
    iterations: list[IterationInfo] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

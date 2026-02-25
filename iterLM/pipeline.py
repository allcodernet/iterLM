import logging
from collections.abc import Callable

from iterLM.client import BackendClient
from iterLM.evaluator import Evaluator
from iterLM.generator import Generator
from iterLM.metrics import MetricsLogger
from iterLM.models import IterationInfo, PipelineResult
from iterLM.refiner import Refiner

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        client: BackendClient,
        config: dict,
        on_iteration: Callable | None = None,
    ):
        self._config = config
        self._generator = Generator(client, config)
        self._evaluator = Evaluator(client, config)
        self._refiner = Refiner(self._generator)
        self._metrics = MetricsLogger(config)
        self.on_iteration = on_iteration

    async def run(
        self,
        messages: list[dict],
        overrides: dict | None = None,
        on_iteration: Callable | None = None,
    ) -> PipelineResult:
        max_iter = self._config["refinement"]["max_iterations"]
        stop_on_no_error = self._config["refinement"]["stop_on_no_error"]

        self._metrics.reset()
        iterations: list[IterationInfo] = []

        # Step 1: Initial generation
        current = await self._generator.generate(messages, overrides=overrides)
        logger.info("Initial generation: %s", current.text[:80])

        # Evaluate -> Refine loop
        converged = False
        min_error_index = 0  # error index must strictly increase (1-based)
        for i in range(max_iter):
            try:
                evaluation = await self._evaluator.evaluate(current.text)
            except Exception:
                logger.warning("Evaluator failed at iteration %d, stopping", i + 1)
                break

            self._metrics.log_iteration(
                iteration=len(iterations),
                text=current.text,
                error_index=evaluation.error_index,
            )

            # Reject errors at or behind the accepted prefix (must advance)
            if (
                evaluation.has_error
                and evaluation.error_index is not None
                and evaluation.error_index <= min_error_index
            ):
                logger.info(
                    "Evaluator reported error at word %d but minimum is %d, treating as converged",
                    evaluation.error_index,
                    min_error_index,
                )
                evaluation = evaluation.__class__(has_error=False)

            iteration_info = IterationInfo(
                iteration=len(iterations),
                generation=current,
                evaluation=evaluation,
            )
            iterations.append(iteration_info)

            callback = on_iteration or self.on_iteration
            if callback:
                callback(iteration_info)

            if not evaluation.has_error:
                logger.info("Converged after %d iterations", len(iterations))
                converged = True
                break

            if evaluation.error_char_position is not None:
                min_error_index = evaluation.error_index
                logger.info(
                    "Error at word %d (char %d), refining (iteration %d/%d)",
                    evaluation.error_index,
                    evaluation.error_char_position,
                    i + 1,
                    max_iter,
                )
                try:
                    current = await self._refiner.refine(
                        current.text, evaluation.error_char_position,
                        messages, overrides=overrides,
                    )
                except Exception:
                    logger.warning("Refiner failed at iteration %d, stopping", i + 1)
                    break
            else:
                # has_error but no char position (out-of-range index) — can't refine
                logger.warning(
                    "Error at word %d but no char position, stopping",
                    evaluation.error_index,
                )
                break

        if not converged:
            logger.warning("Reached max iterations (%d) without convergence", max_iter)

        return PipelineResult(
            final_text=current.text,
            iterations=iterations,
            metrics=self._metrics.summary(),
        )

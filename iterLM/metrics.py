import json
import logging

logger = logging.getLogger(__name__)


class MetricsLogger:
    def __init__(self, config: dict):
        metrics_config = config["metrics"]
        self._enabled = metrics_config["enabled"]
        self._log_file = metrics_config["log_file"]
        self._iterations: list[dict] = []

    def reset(self) -> None:
        self._iterations.clear()

    def log_iteration(
        self,
        iteration: int,
        text: str,
        error_index: int | None,
    ) -> None:
        entry = {
            "iteration": iteration,
            "text_length": len(text),
            "error_index": error_index,
        }
        self._iterations.append(entry)

        if not self._enabled:
            return

        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def summary(self) -> dict:
        if not self._iterations:
            return {"total_iterations": 0, "converged": False, "text_changes": []}

        text_changes = []
        for i in range(1, len(self._iterations)):
            prev_len = self._iterations[i - 1]["text_length"]
            curr_len = self._iterations[i]["text_length"]
            text_changes.append(abs(curr_len - prev_len))

        last_error = self._iterations[-1]["error_index"]

        return {
            "total_iterations": len(self._iterations),
            "converged": last_error is None,
            "text_changes": text_changes,
        }

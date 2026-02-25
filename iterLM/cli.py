"""CLI entry point with rich terminal UI for iterLM."""

import argparse
import asyncio
import logging

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from iterLM.client import BackendClient
from iterLM.config import load_config
from iterLM.models import IterationInfo
from iterLM.pipeline import Pipeline


class TerminalUI:
    def __init__(self, model: str, backend_url: str, max_iterations: int):
        self._model = model
        self._url = backend_url
        self._max_iter = max_iterations
        self._current_text = ""
        self._iteration = 0
        self._status = "generating"
        self._error_word: int | None = None
        self._live: Live | None = None

    def _build_panel(self) -> Panel:
        header = f"{self._model} · {self._url} · iter {self._iteration}/{self._max_iter} · {self._status}"

        body = Text(self._current_text or "Waiting for initial generation...")
        if self._error_word is not None:
            body.append(f"\n\n  ▲ error: word {self._error_word}", style="bold red")

        return Panel(
            body,
            title="iterLM",
            subtitle=header,
            expand=True,
        )

    def on_iteration(self, info: IterationInfo) -> None:
        self._current_text = info.generation.text
        self._iteration = info.iteration + 1

        if info.evaluation and info.evaluation.has_error:
            self._status = "refining"
            self._error_word = info.evaluation.error_index
        else:
            self._status = "converged"
            self._error_word = None

        if self._live:
            self._live.update(self._build_panel())

    def start(self) -> Live:
        self._live = Live(self._build_panel(), refresh_per_second=4)
        return self._live


async def _run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    backend_cfg = config["backend"]

    client = BackendClient(
        base_url=backend_cfg["url"],
        model=backend_cfg["model"],
        api_key=backend_cfg.get("api_key", ""),
        timeout=backend_cfg.get("timeout", 120),
    )

    ui = TerminalUI(
        model=backend_cfg["model"],
        backend_url=backend_cfg["url"],
        max_iterations=config["refinement"]["max_iterations"],
    )

    pipeline = Pipeline(client, config, on_iteration=ui.on_iteration)
    messages = [{"role": "user", "content": args.prompt}]

    try:
        with ui.start():
            result = await pipeline.run(messages)
    finally:
        await client.close()

    console = Console()
    console.print()
    console.print(f"[bold]Iterations:[/bold] {result.metrics.get('total_iterations', 'N/A')}")
    console.print(f"[bold]Converged:[/bold] {result.metrics.get('converged', 'N/A')}")

    if result.metrics.get("text_changes"):
        console.print(f"[bold]Text changes:[/bold] {result.metrics['text_changes']}")


def main():
    parser = argparse.ArgumentParser(description="iterLM: iterative LLM refinement proxy")
    parser.add_argument("--prompt", "-p", required=True, help="Text prompt for generation")
    parser.add_argument("--config", "-c", default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show debug logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

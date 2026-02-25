"""OpenAI-compatible chat completion server for iterLM with iterative refinement."""

import json
import logging
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from iterLM.client import BackendClient
from iterLM.config import load_config
from iterLM.models import IterationInfo
from iterLM.pipeline import Pipeline

logger = logging.getLogger(__name__)

# ANSI escape sequences
_CSI_HOME = "\033[H"     # cursor to top-left
_CSI_CLEAR = "\033[J"    # clear from cursor to end of screen
_YELLOW = "\033[33m"
_GREEN = "\033[32m"
_BLUE = "\033[34m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RESET = "\033[0m"


# --- Server Display ---

class ServerDisplay:
    """Terminal display using ANSI escape codes for in-place updates."""

    def __init__(self, model: str, url: str, host: str, port: int, max_iter: int):
        self._model = model
        self._url = url
        self._host = host
        self._port = port
        self._max_iter = max_iter
        self._iteration = 0
        self._status = "waiting"
        self._generated_text = ""
        self._error_word: int | None = None

    def _refresh(self) -> None:
        line1 = f"{_BOLD}iterLM proxy{_RESET} {_CYAN}{self._model}{_RESET} -> {_CYAN}{self._url}{_RESET} (iters={self._iteration}/{self._max_iter})"
        line2 = f"Listening on {self._host}:{self._port}"

        if self._status == "waiting":
            line3 = f"{_DIM}Waiting for request...{_RESET}"
        elif self._status == "refining":
            line3 = f"{_BOLD}Generated{_RESET}  {_YELLOW}[refining — error at word {self._error_word}]{_RESET}"
        elif self._status == "converged":
            line3 = f"{_BOLD}Generated{_RESET}  {_GREEN}[converged]{_RESET}"
        else:
            line3 = f"{_BOLD}Generated{_RESET}  {_BLUE}[generating...]{_RESET}"

        text = self._generated_text or ""

        out = f"{_CSI_HOME}{_CSI_CLEAR}{line1}\n{line2}\n\n{line3}\n{text}"
        sys.stdout.write(out)
        sys.stdout.flush()

    def on_iteration(self, info: IterationInfo) -> None:
        self._generated_text = info.generation.text
        self._iteration = info.iteration + 1

        if info.evaluation and info.evaluation.has_error:
            self._status = "refining"
            self._error_word = info.evaluation.error_index
        else:
            self._status = "converged"
            self._error_word = None

        self._refresh()

    def on_request_start(self) -> None:
        self._iteration = 0
        self._status = "generating"
        self._generated_text = ""
        self._refresh()

    def on_request_done(self) -> None:
        pass

    def start(self) -> None:
        sys.stdout.write(f"{_CSI_HOME}{_CSI_CLEAR}")
        sys.stdout.flush()
        self._refresh()


# Global display instance, set in __main__
_display: ServerDisplay | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config("config.yaml")
    backend_cfg = config["backend"]

    client = BackendClient(
        base_url=backend_cfg["url"],
        model=backend_cfg["model"],
        api_key=backend_cfg.get("api_key", ""),
        timeout=backend_cfg.get("timeout", 120),
    )
    app.state.pipeline = Pipeline(client, config)
    app.state.config = config
    app.state.client = client

    yield
    await client.close()


app = FastAPI(lifespan=lifespan)


# --- Pydantic models ---

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048
    stream: bool = False


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


# --- Endpoints ---

@app.get("/v1/models")
async def list_models():
    model_name = app.state.config["backend"]["model"]
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": 0,
                "owned_by": "iterLM-proxy",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    gen_overrides = {
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
    }

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # Notify display
    if _display:
        _display.on_request_start()

    iteration_cb = _display.on_iteration if _display else None

    pipeline: Pipeline = app.state.pipeline
    try:
        result = await pipeline.run(messages, overrides=gen_overrides, on_iteration=iteration_cb)
    except httpx.HTTPStatusError as e:
        logger.error("Backend error: %s %s", e.response.status_code, e.response.text)
        raise HTTPException(status_code=502, detail="Backend returned an error")
    except Exception as e:
        logger.error("Pipeline error: %s", e)
        raise HTTPException(status_code=502, detail=str(e))

    if _display:
        _display.on_request_done()

    created = int(time.time())

    if request.stream:
        return StreamingResponse(
            _stream_result(result.final_text, completion_id, created, request.model),
            media_type="text/event-stream",
        )

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[Choice(message=ChoiceMessage(content=result.final_text))],
        usage=Usage(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        ),
    )


async def _stream_result(
    text: str, completion_id: str, created: int, model: str,
) -> AsyncIterator[str]:
    """Stream the final text as a single content chunk + stop + DONE."""
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(chunk)}\n\n"

    stop = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(stop)}\n\n"
    yield "data: [DONE]\n\n"


if __name__ == "__main__":
    # Send all logs to file so they don't corrupt the terminal display
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        filename="iterLM.log",
    )

    config = load_config("config.yaml")
    backend_cfg = config["backend"]
    server_cfg = config.get("server", {})
    host = server_cfg.get("host", "0.0.0.0")
    port = server_cfg.get("port", 8000)

    _display = ServerDisplay(
        model=backend_cfg["model"],
        url=backend_cfg["url"],
        host=host,
        port=port,
        max_iter=config["refinement"]["max_iterations"],
    )
    _display.start()

    # Redirect stderr so uvicorn/traceback output doesn't break the display
    with open("iterLM.log", "a") as stderr_log:
        sys.stderr = stderr_log
        try:
            uvicorn.run(app, host=host, port=port, log_level="error")
        finally:
            sys.stderr = sys.__stderr__

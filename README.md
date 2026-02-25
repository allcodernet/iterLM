# iterLM

**Iterative refinement proxy for LLM APIs.**

## The Problem

Large language models generate text one token at a time, left to right. Once a token is produced, the model cannot go back and fix it — it is committed to that path. If an early token is wrong, every subsequent token builds on that mistake, compounding the error throughout the entire response.

This is a fundamental limitation of autoregressive generation. The model has no mechanism to revise what it has already written. A small hallucination in sentence two can derail the logic of an entire paragraph. A wrong variable name in line three of a code block makes everything that follows incorrect.

## The Solution

iterLM adds an external correction loop. It sits as a transparent middleware between your client (Open WebUI, curl, any OpenAI-compatible app) and your LLM backend (Ollama, LM Studio, vLLM, OpenAI), intercepting each response and iteratively refining it before delivering it to the client.

```
Client (Open WebUI / curl / any app)
    │
    ▼
iterLM Proxy (:8000)              ← OpenAI-compatible API
    │  ┌────────────────────┐
    │  │  1. Generate       │───→ Backend (Ollama, LM Studio, etc.)
    │  │  2. Evaluate       │───→ Backend (find first error)
    │  │  3. Refine         │───→ Backend (regenerate from error point)
    │  │  4. Repeat 2-3     │
    │  └────────────────────┘
    │
    ▼
Refined response → Client
```

The client sees only the final refined response — no metadata, no iteration info. iterLM is invisible.

## How It Works

1. **Generate** — The model produces an initial response via `/v1/chat/completions`.

2. **Evaluate** — The response is split into a numbered word list and sent back to the model with a low-temperature prompt: *"Find the first incorrect word."* The model replies with `ERROR:<word_number>` or `NONE`.

3. **Refine** — Everything before the error is kept as a correct prefix. The prefix is sent back to the model via assistant prefill, and the model regenerates only the part from the error onward.

4. **Repeat** — Steps 2-3 continue until the evaluator finds no errors or the iteration limit is reached. The error position can only advance forward — previously approved text is never re-examined, guaranteeing convergence.

```
Iteration 1:  "The quick brown fox jumps over the lazy dog and eats cheese"
                                                         ▲
                                              ERROR at word 9 ("eats")
                                              Keep words 1-8, regenerate →

Iteration 2:  "The quick brown fox jumps over the lazy dog and sleeps"
              Evaluator returns NONE → converged.
```

## Quick Start

**Requirements:** Python 3.13+, an OpenAI-compatible backend running locally.

```bash
# Install
git clone https://github.com/user/iterLM.git
cd iterLM
uv sync

# Configure your backend in config.yaml
# backend:
#   url: "http://localhost:1234"     # your LM Studio / Ollama URL
#   model: "qwen/qwen3-4b"          # your model name

# Run as proxy server
uv run server.py

# Or use the CLI directly
uv run iterLM --prompt "Explain quicksort in Python"
```

### Use with Open WebUI

1. Start iterLM: `uv run server.py`
2. In Open WebUI, add a new connection pointing to `http://localhost:8000/v1`
3. Select the model — it will appear with the name from your config
4. Chat normally. Responses are refined transparently before reaching you.

## Configuration

All settings are in `config.yaml`. Missing keys fall back to sensible defaults.

```yaml
backend:
  url: "http://localhost:11434"   # OpenAI-compatible API base URL
  model: "llama3.2"              # Model name
  api_key: ""                    # Optional API key
  timeout: 120                   # Request timeout (seconds)

generation:
  max_tokens: 2048
  temperature: 0.7
  top_p: 0.9

evaluation:
  prompt_template: |              # Customizable evaluation prompt
    Review the following numbered word list and identify the first word
    that seems incorrect, out of place, or could be improved. Respond
    with exactly ERROR:<number> or NONE if the text is acceptable.

    {numbered_words}
  max_tokens: 50
  temperature: 0.1               # Low temperature for consistent evaluation

refinement:
  max_iterations: 10              # Maximum refinement cycles
  stop_on_no_error: true          # Stop as soon as evaluator says NONE

metrics:
  enabled: true
  log_file: "metrics.jsonl"       # Per-iteration metrics log

server:
  host: "0.0.0.0"
  port: 8000
```

## Server Terminal

When running `server.py`, the terminal shows a live, in-place status display:

```
iterLM proxy qwen/qwen3-4b -> http://localhost:1234 (iters=3/10)
Listening on 0.0.0.0:8000

Generated  [refining — error at word 42]
Here is a Python implementation of quicksort...
```

The display overwrites itself on each iteration so you can watch the refinement happen in real time. Logs and errors are written to `iterLM.log` to keep the terminal clean.

## Architecture

```
iterLM/
  client.py       # Async HTTP client for OpenAI-compatible backends
  generator.py    # Text generation and prefix-based continuation
  evaluator.py    # Self-critique: find first erroneous word
  refiner.py      # Regenerate from error point using assistant prefill
  pipeline.py     # Orchestrator: generate → evaluate → refine loop
  config.py       # YAML config loader with deep-merge defaults
  metrics.py      # Per-iteration metrics to JSONL
  models.py       # Data classes (GenerationResult, EvaluationResult, etc.)
  cli.py          # CLI with rich terminal UI
server.py         # OpenAI-compatible proxy server (FastAPI + uvicorn)
config.yaml       # Runtime configuration
```

**No local model loading.** iterLM is pure HTTP — it communicates with any OpenAI-compatible backend over the network. The install is lightweight: `httpx`, `fastapi`, `uvicorn`, `pyyaml`, `rich`. No `torch`, no `transformers`.

## Supported Backends

Any server that implements the OpenAI `/v1/chat/completions` endpoint:

| Backend | Default URL |
|---------|-------------|
| Ollama | `http://localhost:11434` |
| LM Studio | `http://localhost:1234` |
| vLLM | `http://localhost:8000` |
| LocalAI | `http://localhost:8080` |
| OpenAI | `https://api.openai.com` (set `api_key`) |

## Testing

```bash
uv run pytest iterLM/tests/ -q
# 43 passed
```

## License

MIT

import copy
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict = {
    "backend": {
        "url": "http://localhost:11434",
        "model": "llama3.2",
        "api_key": "",
        "timeout": 120,
    },
    "generation": {
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.9,
    },
    "evaluation": {
        "prompt_template": (
            "Review the following numbered word list and identify the first word "
            "that seems incorrect, out of place, or could be improved. Respond "
            "with exactly ERROR:<number> where <number> is the word number, or "
            "NONE if the text is acceptable.\n\n{numbered_words}"
        ),
        "max_tokens": 50,
        "temperature": 0.1,
    },
    "refinement": {
        "max_iterations": 10,
        "stop_on_no_error": True,
    },
    "metrics": {
        "enabled": True,
        "log_file": "metrics.jsonl",
    },
    "server": {
        "host": "0.0.0.0",
        "port": 8000,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Returns a new dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str) -> dict:
    """Load config from YAML file, falling back to defaults for missing keys."""
    config_path = Path(path)
    if not config_path.exists():
        logger.warning("Config file %s not found, using defaults", path)
        return copy.deepcopy(DEFAULT_CONFIG)

    with open(config_path, encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}

    return _deep_merge(DEFAULT_CONFIG, user_config)

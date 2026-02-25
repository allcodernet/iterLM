import tempfile
from pathlib import Path

import yaml

from iterLM.config import load_config, DEFAULT_CONFIG


def test_load_config_from_file():
    data = {
        "backend": {"url": "http://localhost:11434", "model": "llama3.2"},
        "generation": {"max_tokens": 128},
        "refinement": {"max_iterations": 3},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = f.name

    config = load_config(path)
    assert config["backend"]["url"] == "http://localhost:11434"
    assert config["backend"]["model"] == "llama3.2"
    assert config["generation"]["max_tokens"] == 128
    assert config["refinement"]["max_iterations"] == 3

    Path(path).unlink()


def test_load_config_uses_defaults_for_missing_keys():
    data = {"backend": {"model": "phi3"}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = f.name

    config = load_config(path)
    assert config["backend"]["model"] == "phi3"
    assert config["backend"]["url"] == DEFAULT_CONFIG["backend"]["url"]
    assert config["generation"]["max_tokens"] == DEFAULT_CONFIG["generation"]["max_tokens"]
    assert config["refinement"]["max_iterations"] == DEFAULT_CONFIG["refinement"]["max_iterations"]
    assert config["metrics"]["enabled"] == DEFAULT_CONFIG["metrics"]["enabled"]

    Path(path).unlink()


def test_load_config_missing_file_returns_defaults():
    config = load_config("nonexistent.yaml")
    assert config == DEFAULT_CONFIG


def test_default_config_has_all_sections():
    for section in ("backend", "generation", "evaluation", "refinement", "metrics", "server"):
        assert section in DEFAULT_CONFIG

import json
import tempfile
from pathlib import Path

from iterLM.metrics import MetricsLogger


def test_log_iteration_writes_jsonl():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        path = f.name

    config = {"metrics": {"enabled": True, "log_file": path}}
    logger = MetricsLogger(config)
    logger.log_iteration(iteration=0, text="hello world", error_index=None)
    logger.log_iteration(iteration=1, text="hello there", error_index=2)

    lines = Path(path).read_text().strip().split("\n")
    assert len(lines) == 2

    entry0 = json.loads(lines[0])
    assert entry0["iteration"] == 0
    assert entry0["text_length"] == 11
    assert entry0["error_index"] is None

    entry1 = json.loads(lines[1])
    assert entry1["iteration"] == 1
    assert entry1["error_index"] == 2

    Path(path).unlink()


def test_log_iteration_disabled():
    config = {"metrics": {"enabled": False, "log_file": "should_not_exist.jsonl"}}
    logger = MetricsLogger(config)
    logger.log_iteration(iteration=0, text="test", error_index=None)
    assert not Path("should_not_exist.jsonl").exists()


def test_summary_returns_stats():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        path = f.name

    config = {"metrics": {"enabled": True, "log_file": path}}
    logger = MetricsLogger(config)
    logger.log_iteration(0, "aaa bbb ccc", error_index=1)
    logger.log_iteration(1, "aaa bbb ddd", error_index=None)

    summary = logger.summary()
    assert summary["total_iterations"] == 2
    assert summary["converged"] is True
    assert "text_changes" in summary

    Path(path).unlink()


def test_summary_tracks_text_changes():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        path = f.name

    config = {"metrics": {"enabled": True, "log_file": path}}
    logger = MetricsLogger(config)
    logger.log_iteration(0, "hello world", error_index=1)
    logger.log_iteration(1, "hello there friend", error_index=None)

    summary = logger.summary()
    assert summary["text_changes"][0] == abs(len("hello world") - len("hello there friend"))

    Path(path).unlink()

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_ranker_sample(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "ranker.json"
    args = [
        "--sample", "--train-weeks", "2", "--rounds", "30",
        "--out", str(out),
        "--importance-out", str(tmp_path / "fi.json"),
        "--model-out", str(tmp_path / "ranker.txt"),
    ]
    assert _load("train_ranker").main(args) == 0
    payload = json.loads(out.read_text())
    assert set(payload["metrics"]) == {"ranker", "candidate_order", "popularity_7d"}
    assert payload["metrics"]["ranker"]["coverage"] == 1.0
    assert (tmp_path / "fi.png").exists()
    assert json.loads((tmp_path / "fi.json").read_text())["features"]


def test_tune_ranker_sample(tmp_path):
    pytest.importorskip("optuna")
    out = tmp_path / "tuning.json"
    args = ["--sample", "--trials", "2", "--train-weeks", "1", "--rounds", "20", "--out", str(out)]
    assert _load("tune_ranker").main(args) == 0
    payload = json.loads(out.read_text())
    assert len(payload["trials"]) == 2 and "learning_rate" in payload["best_params"]

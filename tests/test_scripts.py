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
    assert set(payload["ranker_vs"]) == {"candidate_order", "popularity_7d"}
    gain = payload["metrics"]["ranker"]["map@12"] - payload["metrics"]["popularity_7d"]["map@12"]
    assert payload["ranker_vs"]["popularity_7d"]["diff"] == pytest.approx(gain, abs=2e-5)
    assert set(payload["diversity"]) == set(payload["metrics"])
    caps = payload["product_cap"]
    variety = [d["product_variety"] for d in (payload["diversity"]["ranker"], caps["2"]["diversity"], caps["1"]["diversity"])]
    assert variety == sorted(variety) and variety[0] < variety[-1]
    assert (tmp_path / "fi.png").exists()
    assert json.loads((tmp_path / "fi.json").read_text())["features"]


def test_tune_ranker_sample(tmp_path):
    pytest.importorskip("optuna")
    out = tmp_path / "tuning.json"
    args = ["--sample", "--trials", "2", "--train-weeks", "1", "--rounds", "20", "--out", str(out)]
    assert _load("tune_ranker").main(args) == 0
    payload = json.loads(out.read_text())
    assert len(payload["trials"]) == 2 and "learning_rate" in payload["best_params"]


def test_train_sasrec_sample(tmp_path):
    out = tmp_path / "sasrec.json"
    args = ["--sample", "--epochs", "1", "--dim", "16", "--layers", "1", "--negatives", "32",
            "--device", "cpu", "--out", str(out), "--model-out", str(tmp_path / "sasrec.pt")]
    assert _load("train_sasrec").main(args) == 0
    payload = json.loads(out.read_text())
    assert set(payload["standalone"]) == {"sasrec", "popularity_7d"}
    cands = payload["candidates"]
    assert "sasrec" in cands["sources"]
    assert cands["union_with_sasrec"]["recall"] >= cands["union_without_sasrec"]["recall"]
    assert (tmp_path / "sasrec.pt").exists()


def test_train_ranker_with_sasrec(tmp_path):
    out = tmp_path / "ranker.json"
    args = [
        "--sample", "--sasrec", "--sasrec-epochs", "1", "--device", "cpu", "--train-weeks", "2", "--rounds", "20",
        "--out", str(out),
        "--importance-out", str(tmp_path / "fi.json"),
        "--model-out", str(tmp_path / "ranker.txt"),
    ]
    assert _load("train_ranker").main(args) == 0
    payload = json.loads(out.read_text())
    assert "sasrec" in payload["config"]["sources"]
    features = {f["feature"] for f in json.loads((tmp_path / "fi.json").read_text())["features"]}
    assert "sasrec_score" in features


def test_eval_coldstart_sample(tmp_path):
    out = tmp_path / "coldstart.json"
    assert _load("eval_coldstart").main(["--sample", "--weights", "0,0.1", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["query_customers"] > 0
    assert len(payload["runs"]) == 1 + 2 * 2
    assert payload["runs"][0]["name"] == "popularity_7d"


def test_eval_coldstart_needs_embeddings(tmp_path):
    assert _load("eval_coldstart").main(["--embeddings", str(tmp_path / "missing.npz")]) == 1


def test_eval_blend_sample(tmp_path):
    out = tmp_path / "blend.json"
    args = ["--sample", "--steps", "0,2,5", "--half-points", "3", "--out", str(out)]
    assert _load("eval_blend").main(args) == 0
    payload = json.loads(out.read_text())
    assert [r["n"] for r in payload["runs"]] == [0, 2, 5]
    first = payload["runs"][0]
    assert first["blend_h3"]["history_weight"] == 0.0
    assert first["blend_h3"]["map@12"] == first["image"]["map@12"]


def test_build_serving_sample(tmp_path):
    from recsys.serving import RecommendationService

    out = tmp_path / "serving"
    assert _load("build_serving").main(["--sample", "--active-days", "14", "--out", str(out)]) == 0
    service = RecommendationService.load(out)
    assert service.precomputed and service.cold is not None
    assert service.meta["active_days"] == 14


def test_run_baselines_sample_writes_segments(tmp_path):
    out = tmp_path / "baselines.json"
    assert _load("run_baselines").main(["--sample", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    names = {r["name"] for r in payload["runs"]}
    assert set(payload["by_segment"]) == names
    for segs in payload["by_segment"].values():
        assert sum(m["users"] for m in segs.values()) == payload["valid_users"]

import json
import runpy
import sys
from pathlib import Path

from recsys.baselines import PopularityRecommender, RepurchaseRecommender
from recsys.evaluate import evaluate_recommenders, format_table
from recsys.split import time_split

ROOT = Path(__file__).resolve().parents[1]


def test_evaluate_recommenders(sample):
    split = time_split(sample.transactions)
    report = evaluate_recommenders(split, [PopularityRecommender(), RepurchaseRecommender()])
    assert [r.name for r in report.runs] == ["popularity_7d", "repurchase_popularity"]
    assert report.valid_users == len(split.ground_truth())
    for r in report.runs:
        assert 0 <= r.metrics["map@12"] <= 1
        assert r.metrics["coverage"] == 1.0
    table = format_table(report)
    assert table.count("\n") == 3


def test_run_baselines_script(tmp_path, monkeypatch):
    out = tmp_path / "baselines.json"
    monkeypatch.setattr(sys, "argv", ["run_baselines.py", "--sample", "--out", str(out)])
    try:
        runpy.run_path(str(ROOT / "scripts" / "run_baselines.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    assert data["dataset"] == "synthetic"
    assert len(data["runs"]) == 3
    assert "hardware" in data and data["dataset_size"]["transactions"] > 0

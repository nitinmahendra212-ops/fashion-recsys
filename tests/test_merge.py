import numpy as np
import pandas as pd
import pytest

from recsys.candidates import finalize
from recsys.candidates.attributes import AttributeSimilarityCandidates
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.merge import candidate_recall_report, format_report, merge_candidates, sources_in
from recsys.candidates.repurchase import RepurchaseCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.split import time_split


def _frame(rows, source):
    df = pd.DataFrame(rows, columns=["customer_id", "article_id", "score"])
    return finalize(df, source, n=10)


def test_merge_is_wide_with_source_columns():
    a = _frame([(1, 10, 0.9), (1, 11, 0.5), (2, 10, 0.3)], "a")
    b = _frame([(1, 11, 3.0), (1, 12, 1.0)], "b")
    merged = merge_candidates([a, b, a.iloc[:0]])
    assert sources_in(merged) == ["a", "b"]
    row = merged.set_index(["customer_id", "article_id"]).loc[(1, 11)]
    assert row["a_rank"] == 2 and row["b_rank"] == 1
    assert row["n_sources"] == 2 and row["best_rank"] == 1
    assert np.isnan(merged.set_index(["customer_id", "article_id"]).loc[(1, 12), "a_score"])
    assert len(merged) == 4


def test_merge_rejects_duplicate_sources():
    a = _frame([(1, 10, 0.9)], "a")
    with pytest.raises(ValueError):
        merge_candidates([a, a])


def test_merge_empty():
    assert merge_candidates([]).empty


def test_recall_report_counts_hits_per_user():
    a = _frame([(1, 10, 0.9), (1, 11, 0.5), (2, 20, 0.3)], "a")
    b = _frame([(1, 12, 1.0)], "b")
    truth = {1: [10, 12, 13, 14], 2: [21], 3: [30]}
    report = candidate_recall_report(merge_candidates([a, b]), truth, cutoffs=(1, 10))
    assert report["users"] == 3
    assert report["sources"]["a"]["recall"] == pytest.approx(0.25 / 3, abs=1e-4)
    assert report["union_recall"] == pytest.approx(0.5 / 3, abs=1e-4)
    # top-1 by best rank for user 1 is article 10 or 12 (both rank 1)
    assert report["union_recall_at"]["1"] == pytest.approx(0.25 / 3, abs=1e-4)
    assert report["sources"]["b"]["users_covered"] == pytest.approx(1 / 3, abs=1e-3)
    assert "union" in format_report(report)


def test_union_beats_each_source_on_sample(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    users = list(truth)
    sources = [
        RepurchaseCandidates().fit(split.train),
        CooccurrenceCandidates().fit(split.train),
        SegmentTrendingCandidates(sample.customers).fit(split.train),
        AttributeSimilarityCandidates(sample.articles).fit(split.train),
    ]
    merged = merge_candidates(s.generate(users, n=30) for s in sources)
    report = candidate_recall_report(merged, truth)
    best_single = max(m["recall"] for m in report["sources"].values())
    assert report["union_recall"] >= best_single
    assert report["union_recall_at"]["200"] == pytest.approx(report["union_recall"], abs=1e-4)
    assert set(report["sources"]) == {"repurchase", "cooc", "trending", "attr"}


def test_candidate_report_script(tmp_path, monkeypatch):
    import json
    import runpy
    import sys
    from pathlib import Path

    out = tmp_path / "candidates.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "candidate_report.py"
    monkeypatch.setattr(sys, "argv", ["candidate_report.py", "--sample", "--per-source", "20", "--out", str(out)])
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    data = json.loads(out.read_text())
    assert data["config"]["sources"] == ["repurchase", "cooc", "trending", "attr", "image"]
    assert 0 < data["union_recall"] <= 1
    assert all(m["avg_candidates"] <= 20 for m in data["sources"].values())

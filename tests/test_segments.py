import pandas as pd
import pytest

from recsys.baselines import PopularityRecommender, RepurchaseRecommender
from recsys.segments import (
    activity_segments,
    bucket_labels,
    evaluate_by_segment,
    format_segment_table,
)
from recsys.split import time_split


def test_bucket_labels():
    assert bucket_labels() == ["0", "1-4", "5-19", "20+"]
    assert bucket_labels([1, 2, 5]) == ["0", "1", "2-4", "5+"]
    assert bucket_labels([3]) == ["0-2", "3+"]


@pytest.mark.parametrize("edges", [[], [0, 5], [5, 1], [1, 1, 5]])
def test_bucket_labels_rejects_bad_edges(edges):
    with pytest.raises(ValueError):
        bucket_labels(edges)


def test_activity_segments_counts_rows_and_handles_unseen_users():
    train = pd.DataFrame({"customer_id": [1, 1, 1, 1, 1, 2, 2, 3] + [4] * 20, "article_id": 0})
    seg = activity_segments(train, users=[1, 2, 3, 4, 99])
    assert seg == {1: "5-19", 2: "1-4", 3: "1-4", 4: "20+", 99: "0"}


def test_evaluate_by_segment_splits_users():
    truth = {1: [10], 2: [20], 3: [30], 4: []}
    preds = {1: [10], 2: [99], 3: [30]}
    segs = {1: "1-4", 2: "1-4", 4: "0"}
    out = evaluate_by_segment(truth, preds, segs)
    assert set(out) == {"1-4", "unknown", "0"}
    assert out["1-4"]["map@12"] == pytest.approx(0.5)
    assert out["1-4"]["users"] == 2
    assert out["unknown"]["map@12"] == pytest.approx(1.0)
    # user 4 has no ground truth, so the segment has no scored users
    assert out["0"]["users"] == 0
    assert out["0"]["map@12"] == 0.0


def test_repurchase_only_scores_on_users_with_history(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    segs = activity_segments(split.train, list(truth))
    rep = RepurchaseRecommender().fit(split.train)
    out = evaluate_by_segment(truth, rep.recommend(list(truth)), segs)
    if "0" in out:
        assert out["0"]["map@12"] == 0.0
    assert sum(m["users"] for m in out.values()) == sum(1 for v in truth.values() if v)


def test_format_segment_table_orders_buckets(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    segs = activity_segments(split.train, list(truth))
    pop = PopularityRecommender().fit(split.train)
    table = format_segment_table({"pop": evaluate_by_segment(truth, pop.recommend(list(truth)), segs)})
    header = table.splitlines()[0]
    present = [label for label in ["0 (", "1-4 (", "5-19 (", "20+ ("] if label in header]
    assert [header.index(p) for p in present] == sorted(header.index(p) for p in present)
    assert table.splitlines()[2].startswith("| pop |")

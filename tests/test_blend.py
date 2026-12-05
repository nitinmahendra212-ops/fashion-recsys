import pandas as pd
import pytest

from recsys.blend import (
    blend,
    blend_recommendations,
    fused_candidate_order,
    history_weight,
    interaction_counts,
    rank_fusion,
    truncate_history,
)


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def test_history_weight_grows_with_interactions():
    weights = [history_weight(n, half_point=3) for n in range(0, 20)]
    assert weights[0] == 0.0
    assert weights[3] == pytest.approx(0.5)
    assert all(a < b for a, b in zip(weights, weights[1:], strict=False))
    assert weights[-1] < 1.0
    assert history_weight(5, half_point=0) == 1.0


def test_rank_fusion_combines_lists():
    assert rank_fusion([([1, 2, 3], 1.0), ([3, 4], 1.0)], k=4) == [3, 1, 2, 4]
    assert rank_fusion([([1, 2], 1.0), ([3, 4], 0.0)]) == [1, 2]
    assert rank_fusion([([1, 2], 0.5), ([3, 4], 0.5)]) == [1, 3, 2, 4]
    assert rank_fusion([], k=5) == []


def test_blend_moves_from_image_to_history():
    image, history = [1, 2, 3, 4], [5, 6, 7, 8]
    assert blend(image, history, 0, k=4) == image
    assert blend(image, history, 100, k=2) == [5, 6]
    early = blend(image, history, 1, k=4, half_point=3)
    late = blend(image, history, 9, k=4, half_point=3)
    assert early[0] == 1 and late[0] == 5


def test_blend_falls_back_when_one_list_is_empty():
    assert blend([], [5, 6], 0, k=2) == [5, 6]
    assert blend([1, 2], [], 10, k=2) == [1, 2]


def test_blend_recommendations_covers_both_mappings():
    out = blend_recommendations({1: [10, 11]}, {1: [20], 2: [30, 31]}, {1: 0, 2: 4}, k=2)
    assert out == {1: [10, 11], 2: [30, 31]}


def test_fused_candidate_order_prefers_items_from_several_sources():
    merged = pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2],
            "article_id": [10, 11, 12, 10],
            "a_rank": [1.0, 2.0, None, 1.0],
            "b_rank": [None, 1.0, 2.0, None],
            "best_rank": [1.0, 1.0, 2.0, 1.0],
        }
    )
    assert fused_candidate_order(merged, k=2) == {1: [11, 10], 2: [10]}
    assert fused_candidate_order(merged.iloc[:0]) == {}


def test_interaction_counts_counts_distinct_articles():
    tx = _tx([("2020-09-01", 1, 5), ("2020-09-02", 1, 5), ("2020-09-02", 1, 6), ("2020-09-02", 2, 5)])
    assert interaction_counts(tx) == {1: 2, 2: 1}
    assert interaction_counts(tx.iloc[:0]) == {}


def test_truncate_history_keeps_most_recent_articles():
    tx = _tx(
        [
            ("2020-09-01", 1, 10), ("2020-09-02", 1, 11), ("2020-09-03", 1, 12), ("2020-09-04", 1, 10),
            ("2020-09-01", 2, 10), ("2020-09-02", 2, 11),
        ]
    )
    out = truncate_history(tx, [1], n=2)
    assert sorted(out.loc[out.customer_id == 1, "article_id"].tolist()) == [10, 10, 12]
    assert out.loc[out.customer_id == 2, "article_id"].tolist() == [10, 11]
    assert out["t_dat"].is_monotonic_increasing
    assert truncate_history(tx, [1], n=0)["customer_id"].eq(2).all()
    assert len(truncate_history(tx, [1], n=10)) == len(tx)

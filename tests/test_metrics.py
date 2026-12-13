import math

import pytest

from recsys.metrics import ap_at_k, evaluate, map_at_k, ndcg_at_k, recall_at_k


def test_ap_known_values():
    # hits at ranks 1 and 3: (1/1 + 2/3) / 2
    assert ap_at_k([1, 2], [1, 9, 2], k=12) == pytest.approx((1 + 2 / 3) / 2)
    assert ap_at_k([1], [9, 8, 1], k=12) == pytest.approx(1 / 3)
    assert ap_at_k([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_ap_normalised_by_min_len_and_k():
    actual = list(range(20))
    assert ap_at_k(actual, list(range(12)), k=12) == pytest.approx(1.0)
    assert ap_at_k([1, 2], [1, 2], k=1) == pytest.approx(1.0)


def test_empty_inputs():
    assert ap_at_k([], [1, 2]) == 0.0
    assert ap_at_k([1], []) == 0.0
    assert recall_at_k([], [1]) == 0.0
    assert ndcg_at_k([], [1]) == 0.0


def test_duplicate_predictions_count_once():
    assert ap_at_k([1, 2], [1, 1, 1, 2], k=2) == pytest.approx(1.0)
    assert recall_at_k([1, 2], [1, 1], k=2) == pytest.approx(0.5)


def test_ndcg_known_value():
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([1, 2], [9, 1], k=12) == pytest.approx(expected)
    assert ndcg_at_k([1, 2], [1, 2]) == pytest.approx(1.0)


def test_recall_cutoff():
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4], k=2) == pytest.approx(0.5)


def test_map_skips_users_without_truth_and_penalises_missing_preds():
    truth = {1: [10], 2: [20], 3: []}
    preds = {1: [10]}
    assert map_at_k(truth, preds) == pytest.approx(0.5)
    res = evaluate(truth, preds)
    assert res["users"] == 2
    assert res["coverage"] == pytest.approx(0.5)
    assert res["map@12"] == pytest.approx(0.5)


def test_map_empty_truth():
    assert map_at_k({}, {1: [1]}) == 0.0


def test_evaluate_all_truth_lists_empty():
    res = evaluate({1: [], 2: []}, {1: [10]})
    assert res["users"] == 0
    assert res["coverage"] == 0.0
    assert not any(math.isnan(v) for v in res.values())

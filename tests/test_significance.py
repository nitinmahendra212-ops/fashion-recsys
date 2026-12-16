import numpy as np
import pytest

from recsys.metrics import map_at_k, recall_at_k
from recsys.significance import bootstrap_means, compare_to_references, paired_bootstrap, user_scores


def _case(n: int, hits_a: int, hits_b: int):
    """``n`` customers with one purchase each; model A hits the first ``hits_a``, B the first ``hits_b``."""
    truth = {u: [u] for u in range(n)}
    a = {u: [u if u < hits_a else -1] for u in range(n)}
    b = {u: [u if u < hits_b else -1] for u in range(n)}
    return truth, a, b


def test_user_scores_match_map_and_skip_empty_truth():
    truth = {1: [10], 2: [20, 21], 3: []}
    preds = {1: [10], 2: [99, 20]}
    scores = user_scores(truth, preds)
    assert len(scores) == 2
    assert scores.mean() == pytest.approx(map_at_k(truth, preds))


def test_identical_models_have_zero_width_interval():
    truth, a, _ = _case(50, 10, 10)
    res = paired_bootstrap(truth, a, a)
    assert (res.diff, res.ci_low, res.ci_high) == (0.0, 0.0, 0.0)
    assert not res.significant


def test_clear_gain_is_significant_and_antisymmetric():
    truth, a, b = _case(1000, 300, 100)
    ab, ba = paired_bootstrap(truth, a, b), paired_bootstrap(truth, b, a)
    assert ab.diff == pytest.approx(0.2)
    assert ab.ci_low < ab.diff < ab.ci_high
    assert ab.significant and ba.significant
    assert ba.diff == pytest.approx(-ab.diff)
    assert ba.ci_high < 0


def test_single_extra_hit_is_not_significant():
    truth, a, b = _case(1000, 101, 100)
    assert not paired_bootstrap(truth, a, b).significant


def test_bootstrap_spread_matches_standard_error():
    rng = np.random.default_rng(1)
    values = np.where(rng.random(5000) < 0.1, rng.normal(0.3, 0.2, 5000), 0.0)
    means = bootstrap_means(values, n_boot=4000)
    assert means.mean() == pytest.approx(values.mean(), abs=5e-4)
    assert means.std() == pytest.approx(values.std() / np.sqrt(len(values)), rel=0.06)


def test_seed_makes_result_reproducible():
    truth, a, b = _case(200, 60, 40)
    assert paired_bootstrap(truth, a, b, seed=3) == paired_bootstrap(truth, a, b, seed=3)


def test_other_metric():
    truth = {1: [1, 2], 2: [3]}
    res = paired_bootstrap(truth, {1: [1]}, {}, metric=recall_at_k)
    assert res.diff == pytest.approx(0.25)


def test_rejects_bad_input():
    truth, a, b = _case(5, 2, 1)
    with pytest.raises(ValueError):
        paired_bootstrap({1: []}, {}, {})
    with pytest.raises(ValueError):
        paired_bootstrap(truth, a, b, confidence=1.0)
    with pytest.raises(ValueError):
        paired_bootstrap(truth, a, b, n_boot=0)


def test_compare_to_references_is_json_ready():
    truth, a, b = _case(100, 50, 10)
    out = compare_to_references(truth, a, {"b": b, "self": a})
    assert out["b"]["significant"] is True and out["self"]["significant"] is False
    assert out["b"]["users"] == 100

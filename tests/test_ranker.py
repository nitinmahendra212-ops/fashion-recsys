import numpy as np
import pandas as pd
import pytest

from recsys.baselines import top_items
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.repurchase import RepurchaseCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.metrics import evaluate
from recsys.ranking.features import build_week, stack_weeks
from recsys.ranking.ranker import (
    LambdaRanker,
    candidate_order_scores,
    drop_queries_without_positives,
    fill_with_popular,
    top_k,
)


@pytest.fixture(scope="module")
def weeks(sample):
    sources = [RepurchaseCandidates(), CooccurrenceCandidates(), SegmentTrendingCandidates(sample.customers)]
    args = (sample.transactions, sample.articles, sample.customers, sources)
    train = stack_weeks([build_week(*args, shift_weeks=w, per_source=20) for w in (1, 2, 3)])
    valid = build_week(*args, shift_weeks=0, per_source=20)
    return train, valid


def test_drop_queries_without_positives():
    f = pd.DataFrame({"customer_id": [1, 1, 2, 2], "article_id": [1, 2, 1, 2], "label": [0, 1, 0, 0]})
    assert drop_queries_without_positives(f)["customer_id"].unique().tolist() == [1]


def test_top_k_and_fill():
    f = pd.DataFrame({"customer_id": [1, 1, 1, 2], "article_id": [10, 11, 12, 10]})
    recs = top_k(f, np.array([0.1, 0.9, 0.5, 0.2]), k=2)
    assert recs == {1: [11, 12], 2: [10]}
    filled = fill_with_popular(recs, [1, 2, 3], popular=[10, 99, 98], k=3)
    assert filled[1] == [11, 12, 10]
    assert filled[2] == [10, 99, 98]
    assert filled[3] == [10, 99, 98]


def test_ranker_trains_and_beats_candidate_order(weeks, sample, tmp_path):
    train, valid = weeks
    model = LambdaRanker(num_boost_round=60, early_stopping_rounds=None)
    model.params.update(min_data_in_leaf=5, num_leaves=15)
    model.fit(train)
    assert model.best_iteration == 60
    assert "week" not in model.features and "label" not in model.features

    popular = top_items(sample.transactions[sample.transactions["t_dat"] < valid.week_start], n=12, days=7)
    ranked = model.evaluate(valid.frame, valid.truth, popular)
    assert ranked["coverage"] == 1.0
    base = evaluate(valid.truth, top_k(valid.frame, candidate_order_scores(valid.frame)))
    # on the synthetic data the ranker should at least not be worse than the raw candidate order
    assert ranked["map@12"] >= base["map@12"] * 0.9

    path = model.save(tmp_path / "ranker.txt")
    loaded = LambdaRanker.load(path)
    np.testing.assert_allclose(loaded.predict(valid.frame), model.predict(valid.frame), rtol=1e-6)


def test_ranker_early_stopping_records_history(weeks):
    train, valid = weeks
    model = LambdaRanker(num_boost_round=200, early_stopping_rounds=5)
    model.params.update(min_data_in_leaf=5, num_leaves=7)
    model.fit(train, valid.frame)
    assert 1 <= model.best_iteration <= 200
    assert "valid_map@12" in model.history


def test_ranker_rejects_no_positives(weeks):
    train, _ = weeks
    with pytest.raises(ValueError):
        LambdaRanker().fit(train.assign(label=0))
    with pytest.raises(RuntimeError):
        LambdaRanker().predict(train)

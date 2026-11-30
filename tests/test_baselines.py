import pandas as pd

from recsys.baselines import PopularityRecommender, RepurchaseRecommender, top_items
from recsys.metrics import map_at_k, mean_recall_at_k
from recsys.split import time_split


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def test_top_items_recent_window_and_ties():
    tx = _tx(
        [
            ("2020-09-01", 1, 10),
            ("2020-09-01", 2, 10),
            ("2020-09-01", 3, 10),
            ("2020-09-20", 1, 30),
            ("2020-09-21", 2, 20),
            ("2020-09-21", 3, 20),
        ]
    )
    assert top_items(tx, n=3) == [10, 20, 30]
    assert top_items(tx, n=3, days=7) == [20, 30]


def test_popularity_same_list_for_all():
    tx = _tx([("2020-09-21", 1, 5), ("2020-09-21", 2, 5), ("2020-09-21", 2, 6)])
    recs = PopularityRecommender(days=7).fit(tx).recommend([1, 2, 99], k=2)
    assert recs == {1: [5, 6], 2: [5, 6], 99: [5, 6]}


def test_repurchase_orders_by_recency_and_fills():
    tx = _tx(
        [
            ("2020-09-01", 1, 100),
            ("2020-09-10", 1, 200),
            ("2020-09-21", 1, 300),
            ("2020-09-21", 2, 400),
            ("2020-09-21", 3, 400),
        ]
    )
    rec = RepurchaseRecommender(lookback_days=14, popular_days=7).fit(tx)
    out = rec.recommend([1, 7], k=4)
    # 100 is outside the lookback window; 300 is also popular so it is not repeated
    assert out[1] == [300, 200, 400]
    # unknown users get popular items only
    assert out[7][0] == 400


def test_repurchase_beats_popularity_on_sample(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    users = list(truth)
    pop = PopularityRecommender(days=7).fit(split.train).recommend(users)
    rep = RepurchaseRecommender().fit(split.train).recommend(users)
    assert mean_recall_at_k(truth, rep) > mean_recall_at_k(truth, pop)
    assert map_at_k(truth, pop) > 0

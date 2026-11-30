import pandas as pd

from recsys.candidates import CANDIDATE_COLUMNS, to_recommendations
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.metrics import mean_recall_at_k
from recsys.split import time_split


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def test_pairs_respect_gap_and_normalise():
    tx = _tx(
        [
            # customers 1 and 2 buy A then B within a few days
            ("2020-09-10", 1, 1),
            ("2020-09-12", 1, 2),
            ("2020-09-10", 2, 1),
            ("2020-09-11", 2, 2),
            # customer 3 buys A and C far apart: not a pair
            ("2020-09-01", 3, 1),
            ("2020-09-20", 3, 3),
        ]
    )
    model = CooccurrenceCandidates(window_days=30, max_gap_days=7).fit(tx)
    assert model.neighbours(1) == [2]
    w = model.pairs.set_index(["article_id", "neighbour"])["weight"]
    # A was bought by 3 customers, 2 of them also bought B
    assert abs(w[(1, 2)] - 2 / 3) < 1e-6
    assert w[(2, 1)] == 1.0
    assert (1, 3) not in w.index


def test_generate_scores_neighbours_of_recent_items():
    tx = _tx(
        [
            ("2020-09-10", 1, 1),
            ("2020-09-10", 1, 2),
            ("2020-09-11", 2, 1),
            ("2020-09-11", 2, 3),
            ("2020-09-20", 9, 1),
        ]
    )
    model = CooccurrenceCandidates(window_days=30, seed_days=30).fit(tx)
    cands = model.generate([9, 42], n=5)
    assert list(cands.columns) == CANDIDATE_COLUMNS
    assert set(cands["customer_id"]) == {9}
    assert set(cands["article_id"]) == {2, 3}
    assert cands["rank"].tolist() == [1, 2]


def test_cooccurrence_finds_validation_items(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    model = CooccurrenceCandidates().fit(split.train)
    cands = model.generate(truth.keys(), n=50)
    assert not cands.empty
    assert cands.groupby("customer_id").size().max() <= 50
    recs = to_recommendations(cands, k=50)
    assert mean_recall_at_k(truth, recs, k=50) > 0.1

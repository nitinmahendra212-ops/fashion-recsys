import numpy as np
import pandas as pd

from recsys.candidates import to_recommendations
from recsys.candidates.trending import SegmentTrendingCandidates, age_band, preferred_channel
from recsys.metrics import mean_recall_at_k
from recsys.split import time_split


def test_age_band_handles_missing():
    bands = age_band(pd.Series([18.0, 25.0, np.nan, 70.0]))
    assert bands.tolist() == [0, 1, -1, 5]


def test_preferred_channel_tie_break():
    tx = pd.DataFrame({"customer_id": [1, 1, 2, 2, 2], "sales_channel_id": [1, 2, 2, 2, 1]})
    assert preferred_channel(tx).to_dict() == {1: 1, 2: 2}


def test_segments_get_their_own_trends():
    customers = pd.DataFrame({"customer_id": [1, 2, 3, 4, 5], "age": [20.0, 21.0, 60.0, 61.0, np.nan]})
    tx = pd.DataFrame(
        {
            "t_dat": pd.to_datetime(["2020-09-20"] * 4 + ["2020-09-21"] * 2),
            "customer_id": [1, 2, 3, 4, 1, 3],
            "article_id": [10, 10, 20, 20, 11, 21],
            "sales_channel_id": [2, 2, 2, 2, 2, 2],
        }
    )
    model = SegmentTrendingCandidates(customers, window_days=7).fit(tx)
    recs = to_recommendations(model.generate([2, 4, 99], n=3))
    assert recs[2][0] == 10 and set(recs[2]) == {10, 11}
    assert recs[4][0] == 20 and set(recs[4]) == {20, 21}
    # unknown customer has no age and no channel and no trend in band -1
    assert 99 not in recs


def test_trending_on_sample(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    model = SegmentTrendingCandidates(sample.customers).fit(split.train)
    cands = model.generate(truth.keys(), n=50)
    assert set(truth) <= set(cands["customer_id"])
    assert mean_recall_at_k(truth, to_recommendations(cands, k=50), k=50) > 0.3

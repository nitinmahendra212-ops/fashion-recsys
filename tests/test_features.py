import numpy as np
import pandas as pd
import pytest

from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.repurchase import RepurchaseCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.ranking.features import (
    add_labels,
    build_features,
    build_week,
    feature_columns,
    item_features,
    stack_weeks,
    user_features,
    user_item_features,
)


@pytest.fixture
def tiny():
    tx = pd.DataFrame(
        {
            "t_dat": pd.to_datetime(["2020-09-01", "2020-09-10", "2020-09-14", "2020-09-14", "2020-09-12"]),
            "customer_id": np.array([1, 1, 1, 2, 2], dtype=np.int64),
            "article_id": np.array([10, 10, 11, 11, 12], dtype=np.int32),
            "price": np.array([0.02, 0.02, 0.04, 0.03, 0.01], dtype=np.float32),
            "sales_channel_id": np.array([2, 2, 1, 2, 2], dtype=np.int8),
        }
    )
    articles = pd.DataFrame(
        {
            "article_id": np.array([10, 11, 12], dtype=np.int32),
            "product_type_name": pd.Categorical(["Dress", "Skirt", "Dress"]),
            "product_group_name": pd.Categorical(["Full", "Lower", "Full"]),
            "colour_group_name": pd.Categorical(["Black", "Black", "Red"]),
        }
    )
    customers = pd.DataFrame(
        {"customer_id": np.array([1, 2], dtype=np.int64), "age": [25.0, 41.0], "FN": [1, 0], "Active": [1, 0]}
    )
    return tx, articles, customers, pd.Timestamp("2020-09-15")


def test_user_features(tiny):
    tx, _, customers, end = tiny
    u = user_features(tx, customers, end)
    assert u.loc[1, "u_n_tx"] == 3 and u.loc[1, "u_n_items"] == 2
    assert u.loc[1, "u_days_since_last"] == 1
    assert u.loc[1, "u_n_tx_7d"] == 2  # 09-10 and 09-14
    assert u.loc[2, "u_online_share"] == 1.0
    assert u.loc[1, "u_repeat_share"] == pytest.approx(1 / 3)
    assert u.loc[2, "u_age"] == 41


def test_item_features(tiny):
    tx, articles, customers, end = tiny
    i = item_features(tx, articles, customers, end)
    assert i.loc[10, "i_n_total"] == 2 and i.loc[10, "i_n_buyers"] == 1
    assert i.loc[10, "i_repurchase_rate"] == pytest.approx(0.5)
    assert i.loc[11, "i_days_since_first"] == 1
    assert i.loc[11, "i_buyer_age"] == pytest.approx(33.0)
    assert i.loc[10, "i_n_7d"] == 1
    # same product type gets the same code
    assert i.loc[10, "i_product_type"] == i.loc[12, "i_product_type"]


def test_user_item_features(tiny):
    tx, articles, _, end = tiny
    pairs = pd.DataFrame({"customer_id": [1, 1, 2], "article_id": [10, 12, 10]}, index=[5, 6, 7])
    ui = user_item_features(tx, pairs, articles, end)
    assert list(ui.index) == [5, 6, 7]
    assert ui.loc[5, "ui_n_bought"] == 2 and ui.loc[5, "ui_days_since_bought"] == 5
    assert ui.loc[6, "ui_n_bought"] == 0 and np.isnan(ui.loc[6, "ui_days_since_bought"])
    # customer 1: 2 of 3 purchases are "Full"; article 12 is "Full"
    assert ui.loc[6, "ui_group_share"] == pytest.approx(2 / 3)
    assert ui.loc[6, "ui_colour_share"] == 0.0
    assert ui.loc[7, "ui_group_share"] == pytest.approx(0.5)


def test_build_features_matches_full_history(tiny):
    tx, articles, customers, end = tiny
    # customer 3 has no purchases, customer 1 is left out of the batch
    pairs = pd.DataFrame({"customer_id": [2, 2, 3], "article_id": [10, 12, 11]})
    frame = build_features(pairs, tx, articles, customers, end)
    users = user_features(tx, customers, end).reindex([2, 2, 3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[users.columns], users)
    ui = user_item_features(tx, pairs, articles, end)
    pd.testing.assert_frame_equal(frame[ui.columns], ui)
    # item counts still cover every buyer, not just the customers in the batch
    assert frame.loc[0, "i_n_total"] == 2
    reused = build_features(pairs, tx, articles, customers, end, items=item_features(tx, articles, customers, end))
    pd.testing.assert_frame_equal(reused, frame)


def test_add_labels(tiny):
    tx, *_ = tiny
    frame = pd.DataFrame({"customer_id": [1, 1, 2], "article_id": [10, 99, 12]})
    out = add_labels(frame, tx)
    assert out["label"].tolist() == [1, 0, 1]


def _sources(sample):
    return [RepurchaseCandidates(), CooccurrenceCandidates(), SegmentTrendingCandidates(sample.customers)]


def test_build_week_has_no_leakage(sample):
    week = build_week(sample.transactions, sample.articles, sample.customers, _sources(sample), shift_weeks=1, per_source=20)
    f = week.frame
    assert set(f["customer_id"]) <= set(week.truth)
    assert f["label"].sum() > 0
    assert not f.duplicated(["customer_id", "article_id"]).any()
    # features only look at history before the target week
    assert (f["u_days_since_last"].dropna() >= 1).all()
    assert (f["i_days_since_last"].dropna() >= 1).all()
    feats = week.features
    assert "label" not in feats and "customer_id" not in feats
    assert {"repurchase_rank", "cooc_score", "u_n_tx", "i_trend", "ui_group_share"} <= set(feats)


def test_build_week_max_users_and_stack(sample):
    srcs = _sources(sample)
    w0 = build_week(sample.transactions, sample.articles, sample.customers, srcs, shift_weeks=1, max_users=20)
    w1 = build_week(sample.transactions, sample.articles, sample.customers, srcs, shift_weeks=2, max_users=20)
    assert w0.frame["customer_id"].nunique() <= 20 and len(w0.truth) == 20
    stacked = stack_weeks([w0, w1])
    assert set(stacked["week"]) == {0, 1}
    assert "week" not in feature_columns(stacked)
    with pytest.raises(ValueError):
        stack_weeks([])

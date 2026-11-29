import numpy as np
import pandas as pd

from recsys.data import load_dataset
from recsys.synthetic import make_sample_dataset, write_sample_csvs


def test_schema_and_dtypes(sample):
    tx = sample.transactions
    assert list(tx.columns) == ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
    assert tx["article_id"].dtype == np.int32
    assert tx["customer_id"].dtype == np.int64
    assert tx["t_dat"].is_monotonic_increasing
    assert set(tx["article_id"]) <= set(sample.articles["article_id"])
    assert set(tx["customer_id"]) <= set(sample.customers["customer_id"])
    assert sample.articles["article_id"].is_unique


def test_seed_is_reproducible():
    a = make_sample_dataset(n_users=50, n_items=40, seed=3).transactions
    b = make_sample_dataset(n_users=50, n_items=40, seed=3).transactions
    pd.testing.assert_frame_equal(a, b)


def test_has_repurchases_and_skewed_popularity(sample):
    tx = sample.transactions
    assert tx.duplicated(["customer_id", "article_id"]).any()
    counts = tx["article_id"].value_counts()
    assert counts.iloc[0] > 5 * counts.median()


def test_csv_round_trip_through_loader(tmp_path):
    ds = write_sample_csvs(tmp_path / "raw", n_users=30, n_items=25, seed=2)
    loaded = load_dataset(tmp_path / "raw", cache_dir=None)
    assert len(loaded.transactions) == len(ds.transactions)
    assert set(loaded.transactions["customer_id"]) == set(ds.transactions["customer_id"])
    assert set(loaded.transactions["article_id"]) == set(ds.transactions["article_id"])

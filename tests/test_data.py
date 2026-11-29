import numpy as np
import pandas as pd

from recsys.data import customer_hex_to_int, load_dataset

HEX_A = "00000dbacae5abe5e23885899a1fa44253a17956c6d1c3d25f88aa139fdfc657"
HEX_B = "0000423b00ade91418cceaf3b26c6af3dd342b51fd051eec9c12fb36984420fa"


def test_customer_hex_to_int_is_deterministic_and_unique():
    ids = pd.Series([HEX_A, HEX_B, HEX_A])
    out = customer_hex_to_int(ids)
    assert out.dtype == np.int64
    assert out.iloc[0] == out.iloc[2]
    assert out.iloc[0] != out.iloc[1]


def test_load_dataset_from_csv(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(
        {
            "t_dat": ["2020-09-01", "2020-09-02"],
            "customer_id": [HEX_A, HEX_B],
            "article_id": ["0108775015", "0108775044"],
            "price": [0.0508, 0.0169],
            "sales_channel_id": [2, 1],
        }
    ).to_csv(raw / "transactions_train.csv", index=False)
    pd.DataFrame(
        {
            "article_id": ["0108775015", "0108775044"],
            "product_code": [108775, 108775],
            "prod_name": ["Strap top", "Strap top"],
            "product_type_name": ["Vest top", "Vest top"],
            "colour_group_name": ["Black", "White"],
            "detail_desc": ["Jersey top", None],
        }
    ).to_csv(raw / "articles.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": [HEX_A, HEX_B],
            "FN": [None, 1.0],
            "Active": [None, 1.0],
            "club_member_status": ["ACTIVE", "ACTIVE"],
            "fashion_news_frequency": ["NONE", "Regularly"],
            "age": [49, 25],
            "postal_code": ["p1", "p2"],
        }
    ).to_csv(raw / "customers.csv", index=False)

    ds = load_dataset(raw, cache_dir=tmp_path / "cache")
    tx = ds.transactions
    assert tx["article_id"].dtype == np.int32
    assert tx["customer_id"].dtype == np.int64
    assert pd.api.types.is_datetime64_any_dtype(tx["t_dat"])
    assert tx["article_id"].tolist() == [108775015, 108775044]
    assert ds.articles["detail_desc"].tolist() == ["Jersey top", ""]
    assert set(ds.customers["customer_id"]) == set(tx["customer_id"])

    # second load comes from the parquet cache
    assert (tmp_path / "cache" / "transactions.parquet").exists()
    cached = load_dataset(raw, cache_dir=tmp_path / "cache")
    pd.testing.assert_frame_equal(cached.transactions, tx)

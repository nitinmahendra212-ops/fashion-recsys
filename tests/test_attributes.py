import numpy as np
import pandas as pd
from scipy import sparse

from recsys.candidates import CANDIDATE_COLUMNS, to_recommendations
from recsys.candidates.attributes import AttributeSimilarityCandidates, article_text, top_k_cosine
from recsys.metrics import mean_recall_at_k
from recsys.split import time_split


def _articles():
    return pd.DataFrame(
        {
            "article_id": [1, 2, 3, 4, 5],
            "product_code": [10, 10, 20, 30, 40],
            "prod_name": ["slim jeans", "slim jeans", "slim chinos", "summer dress", "linen dress"],
            "product_type_name": ["Trousers", "Trousers", "Trousers", "Dress", "Dress"],
            "colour_group_name": ["Blue", "Black", "Beige", "Red", "White"],
            "detail_desc": ["denim slim fit", "denim slim fit", "cotton slim fit", "floral print", np.nan],
        }
    )


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def test_article_text_skips_missing_values():
    text = article_text(_articles())
    assert text.loc[5] == "linen dress dress white"
    assert "nan" not in text.loc[5]


def test_top_k_cosine_matches_dense():
    rng = np.random.default_rng(0)
    q = rng.random((7, 5)).astype(np.float32)
    t = rng.random((9, 5)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    idx, sim = top_k_cosine(sparse.csr_matrix(q), sparse.csr_matrix(t), k=3, batch_size=2)
    expected = np.argsort(-(q @ t.T), axis=1)[:, :3]
    assert (idx == expected).all()
    assert np.all(np.diff(sim, axis=1) <= 1e-7)


def test_neighbours_prefer_similar_attributes_and_damp_colour_variants():
    tx = _tx([("2020-09-20", 1, a) for a in [1, 2, 3, 4, 5]])
    model = AttributeSimilarityCandidates(_articles(), min_similarity=0.0, same_product_weight=0.01).fit(tx)
    nbrs = model.neighbours(1, n=4)
    assert 1 not in nbrs
    # chinos share "slim" and "trousers" with the jeans; the black jeans are damped
    assert nbrs[0] == 3
    assert nbrs.index(2) > 0


def test_pool_is_limited_to_recent_items():
    tx = _tx([("2020-08-01", 1, 3), ("2020-09-20", 2, 1), ("2020-09-20", 2, 4)])
    model = AttributeSimilarityCandidates(_articles(), pool_days=7, min_similarity=0.0).fit(tx)
    assert set(model.pairs["neighbour"]) <= {1, 4}


def test_generate_on_sample(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    model = AttributeSimilarityCandidates(sample.articles).fit(split.train)
    cands = model.generate(truth.keys(), n=30)
    assert list(cands.columns) == CANDIDATE_COLUMNS
    assert cands.groupby("customer_id").size().max() <= 30
    assert (cands["source"] == "attr").all()
    recs = to_recommendations(cands, k=30)
    assert mean_recall_at_k(truth, recs, k=30) > 0.05


def test_unknown_customers_get_nothing(sample):
    split = time_split(sample.transactions)
    model = AttributeSimilarityCandidates(sample.articles).fit(split.train)
    assert model.generate([-1, -2]).empty

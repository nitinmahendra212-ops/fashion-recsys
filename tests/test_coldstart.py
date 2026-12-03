import numpy as np
import pandas as pd
import pytest

from recsys.coldstart import ImageColdStart, recommend_from_references, reference_item_queries
from recsys.embeddings import ArticleEmbeddings
from recsys.metrics import mean_recall_at_k
from recsys.split import time_split
from recsys.synthetic import make_image_embeddings


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


ARTICLES = pd.DataFrame({"article_id": [1, 2, 3, 4], "product_code": [10, 10, 20, 30]})
EMB = ArticleEmbeddings(np.array([1, 2, 3, 4]), np.array([[1.0, 0.0], [0.99, 0.1], [0.9, 0.3], [0.0, 1.0]]))


def test_one_colour_variant_per_product():
    tx = _tx([("2020-09-20", 1, a) for a in [1, 2, 3, 4]])
    model = ImageColdStart(EMB, ARTICLES, popularity_weight=0.0).fit(tx)
    assert model.from_vector(np.array([1.0, 0.0]), k=3)["article_id"].tolist() == [1, 3, 4]
    model.max_per_product = 2
    assert model.from_vector(np.array([1.0, 0.0]), k=3)["article_id"].tolist() == [1, 2, 3]


def test_popularity_breaks_near_ties():
    tx = _tx([("2020-09-20", c, 3) for c in range(20)] + [("2020-09-20", 99, 1), ("2020-09-20", 99, 4)])
    near_tie = np.array([1.0, 0.02])
    plain = ImageColdStart(EMB, ARTICLES, popularity_weight=0.0).fit(tx).from_vector(near_tie, k=2)
    boosted = ImageColdStart(EMB, ARTICLES, popularity_weight=0.2).fit(tx).from_vector(near_tie, k=2)
    assert plain["article_id"].tolist()[0] == 1
    assert boosted["article_id"].tolist()[0] == 3
    assert boosted["score"].is_monotonic_decreasing


def test_only_recently_sold_articles_are_returned():
    tx = _tx([("2020-07-01", 1, 1), ("2020-09-20", 1, 3), ("2020-09-20", 2, 4)])
    out = ImageColdStart(EMB, ARTICLES, pool_days=7).fit(tx).from_vector(np.array([1.0, 0.0]))
    assert 1 not in out["article_id"].tolist()


def test_from_image_uses_encoder(tmp_path):
    tx = _tx([("2020-09-20", 1, a) for a in [1, 3, 4]])
    calls = []

    def encode(paths):
        calls.append(paths)
        return np.array([[0.0, 1.0]])

    model = ImageColdStart(EMB, ARTICLES, encode=encode).fit(tx)
    assert model.from_image(tmp_path / "photo.jpg", k=1)["article_id"].tolist() == [4]
    assert calls[0][0].name == "photo.jpg"
    with pytest.raises(RuntimeError):
        ImageColdStart(EMB, ARTICLES).fit(tx).from_image("x.jpg")


def test_from_article_excludes_the_reference():
    tx = _tx([("2020-09-20", 1, a) for a in [1, 2, 3, 4]])
    model = ImageColdStart(EMB, ARTICLES, max_per_product=0).fit(tx)
    assert model.from_article(1, k=2)["article_id"].tolist() == [2, 3]
    with pytest.raises(KeyError):
        model.from_article(42)


def test_reference_item_queries():
    valid = _tx(
        [
            ("2020-09-17", 1, 3), ("2020-09-16", 1, 1), ("2020-09-18", 1, 1),
            ("2020-09-16", 2, 4),
            ("2020-09-16", 3, 99), ("2020-09-17", 3, 1),
        ]
    )
    queries, truth = reference_item_queries(valid, EMB)
    assert queries == {1: 1}
    assert truth == {1: [3]}


def test_beats_random_on_sample(sample):
    split = time_split(sample.transactions)
    emb = make_image_embeddings(sample.articles)
    queries, truth = reference_item_queries(split.valid, emb)
    assert queries
    model = ImageColdStart(emb, sample.articles).fit(split.train)
    recs = recommend_from_references(model, queries)
    assert all(len(v) <= 12 for v in recs.values())
    rng = np.random.default_rng(0)
    pool = model.index.pool_ids
    random_recs = {c: rng.choice(pool, size=12, replace=False).tolist() for c in queries}
    assert mean_recall_at_k(truth, recs) > mean_recall_at_k(truth, random_recs)

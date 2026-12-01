import numpy as np
import pandas as pd

from recsys.candidates import CANDIDATE_COLUMNS, to_recommendations
from recsys.candidates.image import ImageEmbeddingCandidates
from recsys.embeddings import ArticleEmbeddings
from recsys.metrics import mean_recall_at_k
from recsys.split import time_split
from recsys.synthetic import make_image_embeddings


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def _toy_embeddings():
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.7, 0.7]])
    return ArticleEmbeddings(np.array([1, 2, 3, 4, 5]), vecs)


def test_neighbours_come_from_recent_pool():
    tx = _tx([("2020-08-01", 1, 2), ("2020-09-20", 1, 1), ("2020-09-20", 2, 3), ("2020-09-20", 2, 5)])
    model = ImageEmbeddingCandidates(_toy_embeddings(), pool_days=7).fit(tx)
    # item 2 is the closest match to 1 but has not sold recently
    assert model.neighbours(1) == [5, 3]
    assert 1 not in model.neighbours(1)


def test_similar_to_vector_ranks_by_cosine():
    tx = _tx([("2020-09-20", 1, a) for a in [1, 2, 3, 4, 5]])
    model = ImageEmbeddingCandidates(_toy_embeddings()).fit(tx)
    out = model.similar_to_vector(np.array([0.0, 2.0]), n=3)
    assert out["article_id"].tolist() == [3, 4, 5]
    assert out["score"].is_monotonic_decreasing


def test_items_without_embeddings_are_ignored():
    tx = _tx([("2020-09-20", 1, 1), ("2020-09-20", 1, 99), ("2020-09-20", 2, 3)])
    model = ImageEmbeddingCandidates(_toy_embeddings()).fit(tx)
    assert 99 not in set(model.pairs["article_id"]) | set(model.pairs["neighbour"])
    cands = model.generate([1, 2])
    assert set(cands["customer_id"]) == {1, 2}


def test_empty_pool():
    tx = _tx([("2020-09-20", 1, 99)])
    model = ImageEmbeddingCandidates(_toy_embeddings()).fit(tx)
    assert model.generate([1]).empty
    assert model.similar_to_vector(np.ones(2)).empty


def test_generate_on_sample(sample):
    split = time_split(sample.transactions)
    truth = split.ground_truth()
    model = ImageEmbeddingCandidates(make_image_embeddings(sample.articles)).fit(split.train)
    cands = model.generate(truth.keys(), n=30)
    assert list(cands.columns) == CANDIDATE_COLUMNS
    assert cands.groupby("customer_id").size().max() <= 30
    assert mean_recall_at_k(truth, to_recommendations(cands, k=30), k=30) > 0.05

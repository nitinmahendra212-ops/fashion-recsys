import numpy as np
import pandas as pd
import pytest

from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.repurchase import RepurchaseCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.coldstart import ImageColdStart
from recsys.embeddings import ArticleEmbeddings
from recsys.ranking.features import build_week, item_features, stack_weeks
from recsys.ranking.ranker import LambdaRanker
from recsys.serving import RecommendationService, save_artifacts, score_customers
from recsys.synthetic import make_image_embeddings


def _sources(sample):
    return [RepurchaseCandidates(), CooccurrenceCandidates(), SegmentTrendingCandidates(sample.customers)]


@pytest.fixture(scope="module")
def ranker(sample):
    args = (sample.transactions, sample.articles, sample.customers, _sources(sample))
    train = stack_weeks([build_week(*args, shift_weeks=w, per_source=20) for w in (1, 2)])
    model = LambdaRanker(num_boost_round=20, early_stopping_rounds=None)
    model.params.update(min_data_in_leaf=5, num_leaves=7)
    return model.fit(train)


@pytest.fixture(scope="module")
def artifacts(sample, ranker, tmp_path_factory):
    customers = sorted(sample.transactions["customer_id"].unique().tolist())[:50]
    recs = score_customers(
        sample.transactions, sample.articles, sample.customers, _sources(sample), ranker, customers,
        per_source=20, batch_size=17,
    )
    directory = tmp_path_factory.mktemp("serving")
    save_artifacts(directory, recs, sample.transactions, sample.articles, make_image_embeddings(sample.articles))
    return directory, recs


def test_score_customers_batches(sample, ranker, artifacts):
    _, recs = artifacts
    assert recs and all(1 <= len(v) <= 12 for v in recs.values())
    assert all(len(set(v)) == len(v) for v in recs.values())
    customers = list(recs)[:20]
    single = score_customers(
        sample.transactions, sample.articles, sample.customers, _sources(sample), ranker, customers,
        per_source=20, batch_size=1000,
    )
    assert single == {c: recs[c] for c in customers}


def test_score_customers_computes_item_features_once(sample, ranker, monkeypatch):
    calls = []

    def counted(*args):
        calls.append(1)
        return item_features(*args)

    # patched in both modules: a per-batch call would go through recsys.ranking.features
    monkeypatch.setattr("recsys.serving.item_features", counted)
    monkeypatch.setattr("recsys.ranking.features.item_features", counted)
    customers = sorted(sample.transactions["customer_id"].unique().tolist())[:30]
    score_customers(
        sample.transactions, sample.articles, sample.customers, _sources(sample), ranker, customers,
        per_source=20, batch_size=10,
    )
    assert len(calls) == 1


def test_load_roundtrip(artifacts):
    directory, recs = artifacts
    service = RecommendationService.load(directory)
    assert service.precomputed == recs
    assert len(service.popular) > 0
    assert service.cold is not None and service.cold.encode is None
    known = next(iter(recs))
    assert service.n_interactions[known] > 0


def test_for_customer_pads_and_falls_back(artifacts):
    service = RecommendationService.load(artifacts[0])
    known = next(iter(service.precomputed))
    result = service.for_customer(known, k=20)
    assert result.strategy == "ranker"
    assert len(result.items) == 20 and len(set(result.items)) == 20
    assert result.items[: len(service.precomputed[known])] == service.precomputed[known]
    unknown = service.for_customer(-1, k=5)
    assert unknown.strategy == "popular" and unknown.items == service.popular[:5]


def test_from_vector_blends_for_known_customers(artifacts):
    service = RecommendationService.load(artifacts[0])
    vector = service.cold.embeddings.vectors[0]
    anon = service.from_vector(vector, k=12)
    assert anon.strategy == "image" and len(anon.items) == 12
    known = max(service.precomputed, key=lambda c: service.n_interactions.get(c, 0))
    mixed = service.from_vector(vector, k=12, customer_id=known)
    assert mixed.strategy == "blend"
    assert set(mixed.items) & set(service.precomputed[known])


def test_from_image_bytes_uses_encoder(artifacts):
    service = RecommendationService.load(artifacts[0], encode=lambda paths: np.ones((len(paths), 32)))
    result = service.from_image_bytes(b"fake", k=3)
    assert len(result.items) == 3
    with pytest.raises(RuntimeError):
        RecommendationService(popular=[1]).from_image_bytes(b"x")


def test_service_without_embeddings(sample, tmp_path):
    save_artifacts(tmp_path, {1: [5, 6]}, sample.transactions, sample.articles)
    service = RecommendationService.load(tmp_path)
    assert service.cold is None
    assert service.for_customer(1, k=2).items == [5, 6]
    with pytest.raises(RuntimeError):
        service.from_vector(np.zeros(4))
    assert not (tmp_path / "embeddings.npz").exists()
    assert pd.read_parquet(tmp_path / "recommendations.parquet")["rank"].tolist() == [1, 2]


def test_from_vector_returns_image_matches_beyond_fifty():
    ids = np.arange(1, 81)
    angles = np.linspace(0.0, 1.0, len(ids))
    emb = ArticleEmbeddings(ids, np.column_stack([np.cos(angles), np.sin(angles)]))
    tx = pd.DataFrame({"t_dat": pd.Timestamp("2020-09-20"), "customer_id": 1, "article_id": ids})
    articles = pd.DataFrame({"article_id": ids, "product_code": ids})
    cold = ImageColdStart(emb, articles, popularity_weight=0.0).fit(tx)
    service = RecommendationService(popular=list(range(1000, 1100)), cold=cold)
    result = service.from_vector(np.array([1.0, 0.0]), k=70)
    assert result.items == list(range(1, 71))

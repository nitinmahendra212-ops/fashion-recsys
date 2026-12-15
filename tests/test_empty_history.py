"""Every candidate source should fit on an empty history and return no candidates."""

import numpy as np
import pandas as pd
import pytest

from recsys.candidates import CANDIDATE_COLUMNS, recent_seeds, recent_window
from recsys.candidates.attributes import AttributeSimilarityCandidates
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.image import ImageEmbeddingCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.embeddings import ArticleEmbeddings


def _empty_tx() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t_dat": pd.Series(dtype="datetime64[ns]"),
            "customer_id": pd.Series(dtype="int64"),
            "article_id": pd.Series(dtype="int32"),
            "price": pd.Series(dtype="float32"),
            "sales_channel_id": pd.Series(dtype="int8"),
        }
    )


def test_recent_window_on_empty_input():
    recent, last = recent_window(_empty_tx(), days=7)
    assert recent.empty
    assert last is pd.NaT
    assert recent_seeds(_empty_tx()).empty


def test_recent_window_keeps_whole_last_days():
    tx = pd.DataFrame({"t_dat": pd.to_datetime(["2020-09-01 00:00", "2020-09-14 00:00", "2020-09-20 18:00"])})
    recent, last = recent_window(tx, days=7)
    assert last == pd.Timestamp("2020-09-20")
    assert recent["t_dat"].dt.day.tolist() == [14, 20]


@pytest.fixture
def sources(sample):
    customers = pd.DataFrame({"customer_id": [1, 2], "age": [25.0, np.nan]})
    emb = ArticleEmbeddings(np.array([1, 2, 3]), np.eye(3, dtype=np.float32))
    return [
        CooccurrenceCandidates(),
        SegmentTrendingCandidates(customers),
        AttributeSimilarityCandidates(sample.articles),
        ImageEmbeddingCandidates(emb),
    ]


def test_sources_fit_on_empty_history(sources):
    for source in sources:
        cands = source.fit(_empty_tx()).generate([1, 2], n=10)
        assert list(cands.columns) == CANDIDATE_COLUMNS, source.name
        assert cands.empty, source.name

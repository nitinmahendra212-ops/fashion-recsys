"""Shared setup for the end-to-end scripts."""

from __future__ import annotations

from pathlib import Path

from recsys.candidates.attributes import AttributeSimilarityCandidates
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.image import ImageEmbeddingCandidates
from recsys.candidates.repurchase import RepurchaseCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.data import Dataset
from recsys.embeddings import ArticleEmbeddings
from recsys.ranking.features import CandidateSource
from recsys.synthetic import make_image_embeddings


def classic_sources(ds: Dataset, sample: bool = False, embeddings_path: Path | str | None = None) -> list[CandidateSource]:
    """The non-sequential candidate sources.

    The image source is added with synthetic embeddings for sample runs, and
    with the stored CLIP embeddings when ``embeddings_path`` exists.
    """
    sources: list[CandidateSource] = [
        RepurchaseCandidates(),
        CooccurrenceCandidates(),
        SegmentTrendingCandidates(ds.customers),
        AttributeSimilarityCandidates(ds.articles),
    ]
    if sample:
        sources.append(ImageEmbeddingCandidates(make_image_embeddings(ds.articles)))
    elif embeddings_path is not None and Path(embeddings_path).exists():
        sources.append(ImageEmbeddingCandidates(ArticleEmbeddings.load(embeddings_path)))
    else:
        print(f"no embeddings at {embeddings_path}, skipping the image source")
    return sources

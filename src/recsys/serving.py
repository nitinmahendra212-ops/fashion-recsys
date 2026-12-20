"""Precomputed recommendations and on-request cold start, as used by the API.

Scoring the full candidate + ranker pipeline takes minutes, so known customers
get lists computed offline (``scripts/build_serving.py``) and stored as a
parquet table. Image requests are cheap (one CLIP forward pass and a FAISS
search over a few tens of thousands of vectors) and run per request. A known
customer who also sends a photo gets the two lists blended by their purchase
count (:mod:`recsys.blend`).

Artifact directory layout::

    recommendations.parquet   customer_id, article_id, rank
    interactions.parquet      customer_id, n (distinct articles bought)
    recent_transactions.parquet   t_dat, customer_id, article_id (cold-start pool)
    articles.parquet          article_id, product_code
    embeddings.npz            embeddings for the pool articles
    meta.json                 popular items, half_point, build info
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys.baselines import top_items
from recsys.blend import blend, interaction_counts
from recsys.candidates.merge import merge_candidates
from recsys.coldstart import ImageColdStart
from recsys.embeddings import ArticleEmbeddings, ImageEncoder
from recsys.ranking.features import CandidateSource, build_features, item_features
from recsys.ranking.ranker import LambdaRanker, top_k


@dataclass
class Result:
    """Recommended article ids and which strategy produced them."""

    items: list[int]
    strategy: str


@dataclass
class RecommendationService:
    """Serves precomputed ranker lists, popular items for unknown customers and image cold start."""

    popular: list[int]
    precomputed: dict[int, list[int]] = field(default_factory=dict)
    n_interactions: dict[int, int] = field(default_factory=dict)
    cold: ImageColdStart | None = None
    half_point: float = 3.0
    meta: dict[str, Any] = field(default_factory=dict)

    def _pad(self, items: Sequence[int], k: int) -> list[int]:
        out = list(items)[:k]
        seen = set(out)
        for p in self.popular:
            if len(out) >= k:
                break
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out

    def for_customer(self, customer_id: int, k: int = 12) -> Result:
        items = self.precomputed.get(int(customer_id))
        if items:
            return Result(self._pad(items, k), "ranker")
        return Result(self.popular[:k], "popular")

    def from_vector(self, vector: np.ndarray, k: int = 12, customer_id: int | None = None) -> Result:
        if self.cold is None:
            raise RuntimeError("cold start is not configured")
        image_items = self.cold.from_vector(vector, k=max(k, 50))["article_id"].astype(int).tolist()
        history = self.precomputed.get(int(customer_id), []) if customer_id is not None else []
        if not history:
            return Result(self._pad(image_items, k), "image")
        n = self.n_interactions.get(int(customer_id), 0)
        return Result(self._pad(blend(image_items, history, n, k=k, half_point=self.half_point), k), "blend")

    def from_image_bytes(self, data: bytes, k: int = 12, customer_id: int | None = None, suffix: str = ".jpg") -> Result:
        if self.cold is None or self.cold.encode is None:
            raise RuntimeError("no image encoder configured")
        # the encoder takes file paths, as in the batch embedding job
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            vector = np.asarray(self.cold.encode([path]), dtype=np.float32)[0]
        return self.from_vector(vector, k, customer_id)

    @classmethod
    def load(cls, directory: Path | str, encode: ImageEncoder | None = None) -> RecommendationService:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        recs = pd.read_parquet(d / "recommendations.parquet").sort_values(["customer_id", "rank"])
        precomputed = {int(c): g.astype(int).tolist() for c, g in recs.groupby("customer_id", sort=False)["article_id"]}
        counts = pd.read_parquet(d / "interactions.parquet")
        n_interactions = dict(zip(counts["customer_id"].astype(int), counts["n"].astype(int), strict=True))
        cold = None
        if (d / "embeddings.npz").exists():
            recent = pd.read_parquet(d / "recent_transactions.parquet")
            articles = pd.read_parquet(d / "articles.parquet")
            cold = ImageColdStart(ArticleEmbeddings.load(d / "embeddings.npz"), articles, encode=encode)
            cold.fit(recent)
        return cls(
            popular=[int(a) for a in meta["popular"]],
            precomputed=precomputed,
            n_interactions=n_interactions,
            cold=cold,
            half_point=float(meta.get("half_point", 3.0)),
            meta=meta,
        )


def score_customers(
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
    customers: pd.DataFrame,
    sources: Sequence[CandidateSource],
    ranker: LambdaRanker,
    customer_ids: Iterable[int],
    per_source: int = 30,
    k: int = 12,
    batch_size: int = 50_000,
) -> dict[int, list[int]]:
    """Rank candidates for ``customer_ids`` as of the day after the last transaction.

    Sources are fit and item features computed once on ``transactions``;
    candidates and the remaining features are built in batches of customers to
    bound memory.
    """
    end = transactions["t_dat"].max().normalize() + pd.Timedelta(days=1)
    for src in sources:
        src.fit(transactions)
    items = item_features(transactions, articles, customers, end)
    users = [int(c) for c in customer_ids]
    out: dict[int, list[int]] = {}
    for i in range(0, len(users), batch_size):
        batch = users[i : i + batch_size]
        merged = merge_candidates(src.generate(batch, n=per_source) for src in sources)
        if merged.empty:
            continue
        frame = build_features(merged, transactions, articles, customers, end, items=items)
        out.update(top_k(frame, ranker.predict(frame), k))
    return out


def save_artifacts(
    directory: Path | str,
    recommendations: Mapping[int, Sequence[int]],
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
    embeddings: ArticleEmbeddings | None = None,
    pool_days: int = 28,
    half_point: float = 3.0,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write the files ``RecommendationService.load`` reads: lists, interaction counts, popular items, embeddings."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rows = [(c, a, r) for c, items in recommendations.items() for r, a in enumerate(items, start=1)]
    pd.DataFrame(rows, columns=["customer_id", "article_id", "rank"]).astype(
        {"customer_id": "int64", "article_id": "int32", "rank": "int16"}
    ).to_parquet(d / "recommendations.parquet", index=False)
    counts = interaction_counts(transactions)
    pd.DataFrame({"customer_id": list(counts), "n": list(counts.values())}).astype(
        {"customer_id": "int64", "n": "int32"}
    ).to_parquet(d / "interactions.parquet", index=False)

    last = transactions["t_dat"].max().normalize()
    recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=pool_days - 1)]
    if embeddings is not None:
        recent[["t_dat", "customer_id", "article_id"]].to_parquet(d / "recent_transactions.parquet", index=False)
        cols = [c for c in ("article_id", "product_code") if c in articles]
        articles[cols].to_parquet(d / "articles.parquet", index=False)
        embeddings.subset(recent["article_id"].unique()).save(d / "embeddings.npz")
    meta = {
        "popular": top_items(transactions, n=100, days=7),
        "half_point": half_point,
        "customers": len(recommendations),
        "last_date": str(last.date()),
        **(extra_meta or {}),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d

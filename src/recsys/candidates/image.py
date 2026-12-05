"""Image embedding candidates (CLIP features + FAISS).

Same shape as the attribute source: the target pool is articles sold in the
last ``pool_days``, each seed item gets its nearest visual neighbours from an
inner-product FAISS index over normalised vectors, and a customer's candidates
are the recency-weighted sum over their seeds.

:meth:`ImageEmbeddingCandidates.similar_to_vector` queries the same index with
an arbitrary vector, which is what cold-start recommendations from a reference
photo use.
"""

from __future__ import annotations

from collections.abc import Iterable

import faiss
import numpy as np
import pandas as pd

from recsys.candidates import expand_seeds, recent_seeds
from recsys.embeddings import ArticleEmbeddings, l2_normalize


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact inner-product index. The pool is a few tens of thousands of items, so no IVF needed."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


class ImageEmbeddingCandidates:
    """Visually similar items to recent purchases, from CLIP embeddings in a FAISS index."""

    name = "image"

    def __init__(
        self,
        embeddings: ArticleEmbeddings,
        pool_days: int = 28,
        neighbours_per_item: int = 20,
        min_similarity: float = 0.0,
        seed_days: int = 28,
        seeds_per_user: int = 10,
        half_life_days: float = 7.0,
    ) -> None:
        self.embeddings = embeddings
        self.pool_days = pool_days
        self.neighbours_per_item = neighbours_per_item
        self.min_similarity = min_similarity
        self.seed_days = seed_days
        self.seeds_per_user = seeds_per_user
        self.half_life_days = half_life_days
        self.pool_ids = np.zeros(0, dtype=np.int64)
        self.index: faiss.Index | None = None
        self.pairs = pd.DataFrame(columns=["article_id", "neighbour", "weight"])
        self._seeds = pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])

    def fit(self, transactions: pd.DataFrame) -> ImageEmbeddingCandidates:
        last = transactions["t_dat"].max().normalize()
        recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.pool_days - 1)]
        pool = self.embeddings.subset(recent["article_id"].unique())
        self.pool_ids = pool.article_ids
        self.index = build_index(pool.vectors) if len(pool) else None
        self._seeds = recent_seeds(transactions, self.seed_days, self.seeds_per_user, self.half_life_days)
        self.pairs = self._neighbours(self.embeddings.subset(self._seeds["article_id"].unique()))
        return self

    def _search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None or len(queries) == 0:
            return np.zeros((len(queries), 0), dtype=np.float32), np.zeros((len(queries), 0), dtype=np.int64)
        k = min(k, self.index.ntotal)
        sim, idx = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return sim, idx

    def _neighbours(self, sources: ArticleEmbeddings) -> pd.DataFrame:
        sim, idx = self._search(sources.vectors, self.neighbours_per_item + 1)
        if idx.size == 0:
            return pd.DataFrame(columns=["article_id", "neighbour", "weight"])
        pairs = pd.DataFrame(
            {
                "article_id": np.repeat(sources.article_ids, idx.shape[1]),
                "neighbour": self.pool_ids[idx.ravel()],
                "weight": sim.ravel(),
            }
        )
        pairs = pairs[(idx.ravel() >= 0) & (pairs["article_id"] != pairs["neighbour"])]
        pairs = pairs[pairs["weight"] >= self.min_similarity]
        pairs = pairs.groupby("article_id", sort=False).head(self.neighbours_per_item)
        return pairs.astype({"article_id": np.int32, "neighbour": np.int32, "weight": np.float32}).reset_index(drop=True)

    def neighbours(self, article_id: int, n: int = 10) -> list[int]:
        rows = self.pairs[self.pairs["article_id"] == article_id]
        return rows["neighbour"].head(n).astype(int).tolist()

    def similar_to_vector(self, vector: np.ndarray, n: int = 50) -> pd.DataFrame:
        """Nearest pool articles to an arbitrary embedding: ``article_id, score``."""
        sim, idx = self._search(l2_normalize(np.atleast_2d(vector)), n)
        keep = idx[0] >= 0
        return pd.DataFrame({"article_id": self.pool_ids[idx[0][keep]], "score": sim[0][keep]})

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame:
        ids = pd.Index(np.asarray(list(customer_ids), dtype=np.int64))
        seeds = self._seeds[self._seeds["customer_id"].isin(ids)]
        return expand_seeds(seeds, self.pairs, self.name, n)

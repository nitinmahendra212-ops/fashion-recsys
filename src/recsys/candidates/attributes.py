"""Item similarity candidates from article attributes.

Each article is turned into a short text document (product type, group, colour,
section, garment group, name and the free-text description) and embedded with
TF-IDF. Neighbours are the most cosine-similar articles among those sold in the
last ``pool_days``: most of the 105k articles in the catalogue are no longer on
sale, so restricting the target pool keeps the neighbour table small and the
candidates relevant.

Seeds are the customer's recent purchases, as for co-occurrence. Articles that
share a ``product_code`` (same garment, different colour) are very similar by
construction; ``same_product_weight`` lets them through but damps them so the
list isn't just colour variants.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from recsys.candidates import expand_seeds, recent_seeds

TEXT_COLUMNS: tuple[str, ...] = (
    "prod_name",
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "perceived_colour_master_name",
    "department_name",
    "index_group_name",
    "section_name",
    "garment_group_name",
    "detail_desc",
)


def article_text(articles: pd.DataFrame, columns: Sequence[str] = TEXT_COLUMNS) -> pd.Series:
    """One lower-cased document per article from whichever ``columns`` exist."""
    present = [c for c in columns if c in articles.columns]
    if not present:
        raise ValueError("articles has none of the expected text columns")
    parts = [articles[c].astype(str).replace({"nan": ""}).fillna("") for c in present]
    text = parts[0]
    for part in parts[1:]:
        text = text + " " + part
    return pd.Series(text.str.lower().str.strip().to_numpy(), index=articles["article_id"].to_numpy())


def top_k_cosine(
    query: sparse.csr_matrix,
    target: sparse.csr_matrix,
    k: int,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` target indices and scores for each L2-normalised query row.

    Works in row batches so the dense similarity block stays small.
    """
    n = query.shape[0]
    k = min(k, target.shape[0])
    idx = np.zeros((n, k), dtype=np.int64)
    sim = np.zeros((n, k), dtype=np.float32)
    target_t = target.T.tocsc()
    for start in range(0, n, batch_size):
        block = (query[start : start + batch_size] @ target_t).toarray().astype(np.float32)
        part = np.argpartition(-block, k - 1, axis=1)[:, :k]
        part_sim = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-part_sim, axis=1, kind="stable")
        idx[start : start + batch_size] = np.take_along_axis(part, order, axis=1)
        sim[start : start + batch_size] = np.take_along_axis(part_sim, order, axis=1)
    return idx, sim


class AttributeSimilarityCandidates:
    """Neighbours of recent purchases in TF-IDF space over article attributes and descriptions."""

    name = "attr"

    def __init__(
        self,
        articles: pd.DataFrame,
        pool_days: int = 28,
        neighbours_per_item: int = 20,
        min_similarity: float = 0.1,
        same_product_weight: float = 0.5,
        seed_days: int = 28,
        seeds_per_user: int = 10,
        half_life_days: float = 7.0,
        max_features: int = 20_000,
    ) -> None:
        self.articles = articles
        self.pool_days = pool_days
        self.neighbours_per_item = neighbours_per_item
        self.min_similarity = min_similarity
        self.same_product_weight = same_product_weight
        self.seed_days = seed_days
        self.seeds_per_user = seeds_per_user
        self.half_life_days = half_life_days
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True, dtype=np.float32
        )
        texts = article_text(articles)
        self.article_ids = texts.index.to_numpy(dtype=np.int64)
        self.matrix: sparse.csr_matrix = self.vectorizer.fit_transform(texts.to_numpy())
        self._row = pd.Series(np.arange(len(self.article_ids)), index=self.article_ids)
        self.pairs = pd.DataFrame(columns=["article_id", "neighbour", "weight"])
        self._seeds = pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])

    def fit(self, transactions: pd.DataFrame) -> AttributeSimilarityCandidates:
        last = transactions["t_dat"].max().normalize()
        recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.pool_days - 1)]
        self._seeds = recent_seeds(transactions, self.seed_days, self.seeds_per_user, self.half_life_days)
        pool = self._rows(recent["article_id"].unique())
        sources = self._rows(self._seeds["article_id"].unique())
        self.pairs = self._neighbours(sources, pool)
        return self

    def _rows(self, article_ids: Iterable[int]) -> np.ndarray:
        rows = self._row.reindex(np.asarray(list(article_ids), dtype=np.int64))
        return np.sort(rows.dropna().astype(np.int64).to_numpy())

    def _neighbours(self, sources: np.ndarray, pool: np.ndarray) -> pd.DataFrame:
        empty = pd.DataFrame(columns=["article_id", "neighbour", "weight"])
        if len(sources) == 0 or len(pool) == 0:
            return empty
        # one extra neighbour because an item is usually its own best match
        idx, sim = top_k_cosine(self.matrix[sources], self.matrix[pool], self.neighbours_per_item + 1)
        src = np.repeat(self.article_ids[sources], idx.shape[1])
        nbr = self.article_ids[pool[idx.ravel()]]
        pairs = pd.DataFrame({"article_id": src, "neighbour": nbr, "weight": sim.ravel()})
        pairs = pairs[(pairs["article_id"] != pairs["neighbour"]) & (pairs["weight"] >= self.min_similarity)]
        if "product_code" in self.articles.columns:
            code = pd.Series(self.articles["product_code"].to_numpy(), index=self.articles["article_id"].to_numpy())
            same = code.reindex(pairs["article_id"]).to_numpy() == code.reindex(pairs["neighbour"]).to_numpy()
            pairs.loc[same, "weight"] *= self.same_product_weight
        pairs = pairs.sort_values(["article_id", "weight", "neighbour"], ascending=[True, False, True])
        pairs = pairs.groupby("article_id", sort=False).head(self.neighbours_per_item)
        pairs = pairs.astype({"article_id": np.int32, "neighbour": np.int32, "weight": np.float32})
        return pairs.reset_index(drop=True)

    def neighbours(self, article_id: int, n: int = 10) -> list[int]:
        rows = self.pairs[self.pairs["article_id"] == article_id]
        return rows["neighbour"].head(n).astype(int).tolist()

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame:
        ids = pd.Index(np.asarray(list(customer_ids), dtype=np.int64))
        seeds = self._seeds[self._seeds["customer_id"].isin(ids)]
        return expand_seeds(seeds, self.pairs, self.name, n)

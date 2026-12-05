"""Recommendations for a new customer from a single reference image.

A new user on a tailoring marketplace usually has no purchases, just a photo of
something they like. The photo is embedded with the same CLIP model as the
catalogue and matched against articles sold recently (the image source's FAISS
pool). Two adjustments on top of raw visual similarity:

- a small popularity prior, so that among near-identical matches the ones
  people are actually buying come first
- at most ``max_per_product`` colour variants of the same product, otherwise
  the top 12 is often one garment in six colours

Offline evaluation uses a proxy: for validation customers with at least two
distinct purchases, the first article bought that week plays the reference
photo and the others are the targets (:func:`reference_item_queries`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.baselines import Recommendations
from recsys.candidates.image import ImageEmbeddingCandidates
from recsys.embeddings import ArticleEmbeddings, ImageEncoder


class ImageColdStart:
    """Recommendations for a customer with no history, from one reference image."""

    name = "image_cold_start"

    def __init__(
        self,
        embeddings: ArticleEmbeddings,
        articles: pd.DataFrame,
        encode: ImageEncoder | None = None,
        pool_days: int = 28,
        popularity_days: int = 7,
        popularity_weight: float = 0.1,
        max_per_product: int = 1,
        search_depth: int = 200,
    ) -> None:
        self.embeddings = embeddings
        self.encode = encode
        self.popularity_days = popularity_days
        self.popularity_weight = popularity_weight
        self.max_per_product = max_per_product
        self.search_depth = search_depth
        self.index = ImageEmbeddingCandidates(embeddings, pool_days=pool_days, neighbours_per_item=0)
        product = articles.set_index("article_id")["product_code"] if "product_code" in articles else None
        self.product_code = product
        self.popularity = pd.Series(dtype="float32")

    def fit(self, transactions: pd.DataFrame) -> ImageColdStart:
        self.index.fit(transactions)
        last = transactions["t_dat"].max().normalize()
        recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.popularity_days - 1)]
        counts = np.log1p(recent.groupby("article_id").size().astype("float32"))
        self.popularity = counts / counts.max() if len(counts) else counts
        return self

    def from_vector(self, vector: np.ndarray, k: int = 12, exclude: Sequence[int] = ()) -> pd.DataFrame:
        """Top ``k`` articles for an image embedding: ``article_id, similarity, popularity, score``."""
        hits = self.index.similar_to_vector(vector, n=self.search_depth)
        hits = hits.rename(columns={"score": "similarity"})
        if exclude:
            hits = hits[~hits["article_id"].isin(list(exclude))]
        hits["popularity"] = self.popularity.reindex(hits["article_id"]).fillna(0.0).to_numpy(dtype=np.float32)
        hits["score"] = hits["similarity"] + self.popularity_weight * hits["popularity"]
        hits = hits.sort_values(["score", "article_id"], ascending=[False, True])
        if self.max_per_product and self.product_code is not None:
            codes = self.product_code.reindex(hits["article_id"]).to_numpy()
            # articles without a known product code count as their own product
            codes = np.where(pd.isna(codes), -hits["article_id"].to_numpy(), codes)
            hits = hits[hits.groupby(codes, sort=False).cumcount().to_numpy() < self.max_per_product]
        return hits.head(k).reset_index(drop=True)

    def from_image(self, image: Path | str, k: int = 12) -> pd.DataFrame:
        if self.encode is None:
            raise RuntimeError("no image encoder configured")
        vector = np.asarray(self.encode([Path(image)]), dtype=np.float32)[0]
        return self.from_vector(vector, k)

    def from_article(self, article_id: int, k: int = 12) -> pd.DataFrame:
        """Use a catalogue article's stored embedding as the reference photo."""
        ref = self.embeddings.subset([article_id])
        if len(ref) == 0:
            raise KeyError(f"no embedding for article {article_id}")
        return self.from_vector(ref.vectors[0], k, exclude=[article_id])


def reference_item_queries(
    valid: pd.DataFrame, embeddings: ArticleEmbeddings, min_items: int = 2
) -> tuple[dict[int, int], dict[int, list[int]]]:
    """First article each customer bought in ``valid`` as the query, the rest as targets.

    Customers whose first article has no embedding, or with fewer than
    ``min_items`` distinct articles, are skipped.
    """
    known = set(embeddings.article_ids.tolist())
    dedup = valid.sort_values("t_dat", kind="stable").drop_duplicates(["customer_id", "article_id"])
    queries: dict[int, int] = {}
    truth: dict[int, list[int]] = {}
    for cust, items in dedup.groupby("customer_id", sort=False)["article_id"]:
        items = items.astype(int).tolist()
        if len(items) < min_items or items[0] not in known:
            continue
        queries[int(cust)] = items[0]
        truth[int(cust)] = items[1:]
    return queries, truth


def recommend_from_references(model: ImageColdStart, queries: Mapping[int, int], k: int = 12) -> Recommendations:
    """Cold-start lists for ``{customer_id: reference article_id}`` (offline evaluation proxy)."""
    return {c: model.from_article(a, k)["article_id"].astype(int).tolist() for c, a in queries.items()}

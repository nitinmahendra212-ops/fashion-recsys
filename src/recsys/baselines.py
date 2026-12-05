"""Simple baselines: global/recent popularity and repurchase.

All recommenders share a small interface: ``fit(transactions)`` on the training
window, then ``recommend(customer_ids, k)`` returning ``{customer_id: [article_id, ...]}``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

import numpy as np
import pandas as pd

Recommendations = dict[int, list[int]]


class Recommender(Protocol):
    """Anything with ``fit(transactions)`` and ``recommend(customer_ids, k)``."""

    name: str

    def fit(self, transactions: pd.DataFrame) -> Recommender: ...

    def recommend(self, customer_ids: Iterable[int], k: int = 12) -> Recommendations: ...


def _recent(transactions: pd.DataFrame, days: int | None) -> pd.DataFrame:
    if days is None or transactions.empty:
        return transactions
    cutoff = transactions["t_dat"].max().normalize() - pd.Timedelta(days=days - 1)
    return transactions[transactions["t_dat"] >= cutoff]


def top_items(transactions: pd.DataFrame, n: int, days: int | None = None) -> list[int]:
    """Most purchased articles, optionally within the last ``days`` days.

    Ties are broken by article id so results are deterministic.
    """
    recent = _recent(transactions, days)
    counts = recent.groupby("article_id").size().reset_index(name="n")
    counts = counts.sort_values(["n", "article_id"], ascending=[False, True])
    return counts["article_id"].head(n).astype(int).tolist()


class PopularityRecommender:
    """Same list for everyone: the most bought items in the last ``days`` days.

    ``days=None`` uses the full training history (global popularity).
    """

    def __init__(self, days: int | None = 7) -> None:
        self.days = days
        self.name = "popularity_global" if days is None else f"popularity_{days}d"
        self._top: list[int] = []

    def fit(self, transactions: pd.DataFrame) -> PopularityRecommender:
        self._top = top_items(transactions, n=200, days=self.days)
        return self

    def recommend(self, customer_ids: Iterable[int], k: int = 12) -> Recommendations:
        top = self._top[:k]
        return {int(c): list(top) for c in customer_ids}


class RepurchaseRecommender:
    """User's own recent purchases first, filled with recent popular items.

    Past items are ordered by a recency-weighted count: each purchase contributes
    ``0.5 ** (age_days / half_life_days)``. Only purchases in the last
    ``lookback_days`` are considered, since H&M repurchases are mostly short-term.
    """

    def __init__(self, lookback_days: int = 28, half_life_days: float = 7.0, popular_days: int = 7) -> None:
        self.lookback_days = lookback_days
        self.half_life_days = half_life_days
        self.popular_days = popular_days
        self.name = "repurchase_popularity"
        self._history: dict[int, list[int]] = {}
        self._popular: list[int] = []

    def fit(self, transactions: pd.DataFrame) -> RepurchaseRecommender:
        self._popular = top_items(transactions, n=200, days=self.popular_days)
        recent = _recent(transactions, self.lookback_days)
        if recent.empty:
            self._history = {}
            return self
        last = transactions["t_dat"].max().normalize()
        age = (last - recent["t_dat"].dt.normalize()).dt.days.to_numpy()
        scored = recent[["customer_id", "article_id"]].assign(w=np.power(0.5, age / self.half_life_days))
        scores = scored.groupby(["customer_id", "article_id"], as_index=False)["w"].sum()
        scores = scores.sort_values(["customer_id", "w", "article_id"], ascending=[True, False, True])
        self._history = {int(c): g.astype(int).tolist() for c, g in scores.groupby("customer_id", sort=False)["article_id"]}
        return self

    def recommend(self, customer_ids: Iterable[int], k: int = 12) -> Recommendations:
        out: Recommendations = {}
        for c in customer_ids:
            own = self._history.get(int(c), [])[:k]
            seen = set(own)
            fill = [a for a in self._popular if a not in seen]
            out[int(c)] = own + fill[: k - len(own)]
        return out

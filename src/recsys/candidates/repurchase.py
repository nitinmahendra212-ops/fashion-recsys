"""The customer's own recent purchases as candidates.

Repurchases are the single strongest signal in this dataset (same item in
another size, basics bought again), so they go into the candidate set with
their recency weight as the score.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from recsys.candidates import finalize, recent_seeds


class RepurchaseCandidates:
    """The customer's own recent purchases, weighted by recency."""

    name = "repurchase"

    def __init__(self, days: int = 28, per_user: int = 20, half_life_days: float = 7.0) -> None:
        self.days = days
        self.per_user = per_user
        self.half_life_days = half_life_days
        self._seeds = pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])

    def fit(self, transactions: pd.DataFrame) -> RepurchaseCandidates:
        self._seeds = recent_seeds(transactions, self.days, self.per_user, self.half_life_days)
        return self

    def generate(self, customer_ids: Iterable[int], n: int = 20) -> pd.DataFrame:
        ids = pd.Index(np.asarray(list(customer_ids), dtype=np.int64))
        seeds = self._seeds[self._seeds["customer_id"].isin(ids)]
        return finalize(seeds.rename(columns={"seed_w": "score"}), self.name, n)

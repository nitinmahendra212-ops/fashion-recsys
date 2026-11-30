"""Item co-occurrence ("bought together") candidates.

Two articles co-occur when the same customer bought both within ``max_gap_days``
of each other. Pair counts are taken over the last ``window_days`` of history
and normalised by the source item's count, which gives an estimate of
P(bought j | bought i) and stops bestsellers from dominating every list.

For a customer, the candidates are the neighbours of the items they bought
recently, scored by the sum of neighbour weights times a recency weight for the
seed item. Items the customer already bought are kept: repurchases are common
and the ranker can learn how much to trust them.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from recsys.candidates import finalize


def _window(transactions: pd.DataFrame, days: int) -> pd.DataFrame:
    cutoff = transactions["t_dat"].max().normalize() - pd.Timedelta(days=days - 1)
    return transactions[transactions["t_dat"] >= cutoff]


class CooccurrenceCandidates:
    name = "cooc"

    def __init__(
        self,
        window_days: int = 28,
        max_gap_days: int = 7,
        neighbours_per_item: int = 20,
        seed_days: int = 28,
        seeds_per_user: int = 10,
        half_life_days: float = 7.0,
        max_events_per_user: int = 50,
    ) -> None:
        self.window_days = window_days
        self.max_gap_days = max_gap_days
        self.neighbours_per_item = neighbours_per_item
        self.seed_days = seed_days
        self.seeds_per_user = seeds_per_user
        self.half_life_days = half_life_days
        self.max_events_per_user = max_events_per_user
        self.pairs: pd.DataFrame = pd.DataFrame(columns=["article_id", "neighbour", "weight"])
        self._seeds: pd.DataFrame = pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])

    def fit(self, transactions: pd.DataFrame) -> "CooccurrenceCandidates":
        self.pairs = self._pair_weights(_window(transactions, self.window_days))
        self._seeds = self._seed_items(transactions)
        return self

    def _pair_weights(self, tx: pd.DataFrame) -> pd.DataFrame:
        # one row per (customer, article, day) keeps the self-join small
        events = tx[["customer_id", "article_id", "t_dat"]].drop_duplicates()
        # a handful of resellers buy hundreds of items; capping them keeps the
        # join roughly linear in the number of events
        events = events.sort_values("t_dat", ascending=False)
        events = events.groupby("customer_id", sort=False).head(self.max_events_per_user)
        joined = events.merge(events, on="customer_id", suffixes=("", "_n"))
        joined = joined[joined["article_id"] != joined["article_id_n"]]
        gap = (joined["t_dat"] - joined["t_dat_n"]).dt.days.abs()
        joined = joined[gap <= self.max_gap_days]
        # count each pair once per customer
        pairs = joined[["customer_id", "article_id", "article_id_n"]].drop_duplicates()
        counts = pairs.groupby(["article_id", "article_id_n"]).size().rename("n").reset_index()
        item_users = events.groupby("article_id")["customer_id"].nunique().rename("item_n")
        counts = counts.join(item_users, on="article_id")
        counts["weight"] = (counts["n"] / counts["item_n"]).astype("float32")
        counts = counts.rename(columns={"article_id_n": "neighbour"})
        counts = counts.sort_values(["article_id", "weight", "neighbour"], ascending=[True, False, True])
        top = counts.groupby("article_id", sort=False).head(self.neighbours_per_item)
        return top[["article_id", "neighbour", "weight"]].reset_index(drop=True)

    def _seed_items(self, transactions: pd.DataFrame) -> pd.DataFrame:
        recent = _window(transactions, self.seed_days)
        if recent.empty:
            return pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])
        last = transactions["t_dat"].max().normalize()
        age = (last - recent["t_dat"].dt.normalize()).dt.days.to_numpy()
        seeds = recent[["customer_id", "article_id"]].assign(seed_w=np.power(0.5, age / self.half_life_days))
        seeds = seeds.groupby(["customer_id", "article_id"], as_index=False)["seed_w"].max()
        seeds = seeds.sort_values(["customer_id", "seed_w"], ascending=[True, False])
        return seeds.groupby("customer_id", sort=False).head(self.seeds_per_user)

    def neighbours(self, article_id: int, n: int = 10) -> list[int]:
        rows = self.pairs[self.pairs["article_id"] == article_id]
        return rows["neighbour"].head(n).astype(int).tolist()

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame:
        ids = pd.Index(np.asarray(list(customer_ids), dtype=np.int64))
        seeds = self._seeds[self._seeds["customer_id"].isin(ids)]
        cands = seeds.merge(self.pairs, on="article_id")
        cands["score"] = cands["seed_w"] * cands["weight"]
        scored = cands.groupby(["customer_id", "neighbour"], as_index=False)["score"].sum()
        scored = scored.rename(columns={"neighbour": "article_id"})
        return finalize(scored, self.name, n)

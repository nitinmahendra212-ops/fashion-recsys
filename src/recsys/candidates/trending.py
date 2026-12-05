"""Segment-level trending candidates.

Customers are grouped by age band and their usual sales channel (online vs
store). Within each segment, items are scored by recency-weighted purchase
counts over the last ``window_days``. Every customer in a segment gets the same
list, so this source mainly helps users with little or no recent history.
Customers with unknown age fall into their own band.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from recsys.candidates import finalize

DEFAULT_AGE_BINS: tuple[float, ...] = (0, 22, 27, 33, 42, 55, 120)


def age_band(age: pd.Series, bins: Sequence[float] = DEFAULT_AGE_BINS) -> pd.Series:
    """Integer band per customer; -1 for missing age."""
    band = pd.cut(age, bins=list(bins), labels=False, right=False)
    return band.fillna(-1).astype("int8")


def preferred_channel(transactions: pd.DataFrame) -> pd.Series:
    """Most used ``sales_channel_id`` per customer (ties go to the lower id)."""
    counts = transactions.groupby(["customer_id", "sales_channel_id"]).size().rename("n").reset_index()
    counts = counts.sort_values(["customer_id", "n", "sales_channel_id"], ascending=[True, False, True])
    return counts.drop_duplicates("customer_id").set_index("customer_id")["sales_channel_id"].astype("int8")


class SegmentTrendingCandidates:
    """Recency-weighted bestsellers within the customer's age band and preferred channel."""

    name = "trending"

    def __init__(
        self,
        customers: pd.DataFrame,
        window_days: int = 7,
        half_life_days: float = 3.0,
        age_bins: Sequence[float] = DEFAULT_AGE_BINS,
        items_per_segment: int = 100,
    ) -> None:
        self.window_days = window_days
        self.half_life_days = half_life_days
        self.items_per_segment = items_per_segment
        self._age = pd.Series(
            age_band(customers["age"], age_bins).to_numpy(),
            index=customers["customer_id"].to_numpy(),
            name="age_band",
        )
        self._channel = pd.Series(dtype="int8")
        self.segment_top: pd.DataFrame = pd.DataFrame(columns=["age_band", "channel", "article_id", "score"])

    def segments(self, customer_ids: Iterable[int]) -> pd.DataFrame:
        ids = np.asarray(list(customer_ids), dtype=np.int64)
        age = self._age.reindex(ids).fillna(-1).astype("int8").to_numpy()
        channel = self._channel.reindex(ids).fillna(0).astype("int8").to_numpy()
        return pd.DataFrame({"customer_id": ids, "age_band": age, "channel": channel})

    def fit(self, transactions: pd.DataFrame) -> SegmentTrendingCandidates:
        self._channel = preferred_channel(transactions)
        last = transactions["t_dat"].max().normalize()
        recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.window_days - 1)]
        age_days = (last - recent["t_dat"].dt.normalize()).dt.days.to_numpy()
        weighted = recent[["customer_id", "article_id"]].assign(w=np.power(0.5, age_days / self.half_life_days))
        seg = self.segments(weighted["customer_id"].unique())
        weighted = weighted.merge(seg, on="customer_id")

        per_seg = weighted.groupby(["age_band", "channel", "article_id"], as_index=False)["w"].sum()
        # channel 0 = unknown channel: use the age band across both channels
        per_band = weighted.groupby(["age_band", "article_id"], as_index=False)["w"].sum().assign(channel=0)
        table = pd.concat([per_seg, per_band], ignore_index=True).rename(columns={"w": "score"})
        table["channel"] = table["channel"].astype("int8")
        table = table.sort_values(["age_band", "channel", "score", "article_id"], ascending=[True, True, False, True])
        self.segment_top = table.groupby(["age_band", "channel"], sort=False).head(self.items_per_segment)
        return self

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame:
        seg = self.segments(customer_ids)
        cands = seg.merge(self.segment_top, on=["age_band", "channel"])
        # segments with no recent sales (e.g. unknown age + channel) fall back to the age band
        missing = seg[~seg["customer_id"].isin(cands["customer_id"])]
        if not missing.empty:
            fallback = self.segment_top[self.segment_top["channel"] == 0].drop(columns="channel")
            cands = pd.concat([cands, missing.drop(columns="channel").merge(fallback, on="age_band")])
        return finalize(cands[["customer_id", "article_id", "score"]], self.name, n)

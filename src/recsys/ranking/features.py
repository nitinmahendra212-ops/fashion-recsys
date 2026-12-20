"""Training and scoring tables for the ranker.

One row per (customer, candidate article) with three groups of features, all
computed from the history *before* the target week so nothing leaks:

- user: activity, recency, spend, channel mix, age
- item: recent sales and trend, item age, price and discount, repurchase rate,
  buyer age, categorical attributes
- user-item: has the user bought it before and how recently, how much of the
  user's history falls in the item's product group / type / colour, price
  relative to the user's usual spend, gap between user age and buyer age

The candidate stage adds its own columns (``<source>_score``, ``<source>_rank``,
``n_sources``, ``best_rank``). The label is 1 when the customer bought the
article in the target week.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from recsys.candidates.merge import KEY, merge_candidates
from recsys.split import time_split

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "index_group_name",
    "garment_group_name",
)
NON_FEATURES = {"customer_id", "article_id", "label", "week"}


class CandidateSource(Protocol):
    """A candidate generator: ``fit`` on history, then ``generate`` n items per customer."""

    name: str

    def fit(self, transactions: pd.DataFrame) -> Any: ...

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame: ...


def _days_before(end: pd.Timestamp, dates: pd.Series) -> pd.Series:
    return (end - dates.dt.normalize()).dt.days.astype("float32")


def _recent(history: pd.DataFrame, end: pd.Timestamp, days: int) -> pd.DataFrame:
    return history[history["t_dat"] >= end - pd.Timedelta(days=days)]


def user_features(history: pd.DataFrame, customers: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Per-customer features indexed by ``customer_id``. ``end`` is the first day of the target week."""
    g = history.groupby("customer_id")
    feats = pd.DataFrame(
        {
            "u_n_tx": g.size(),
            "u_n_items": g["article_id"].nunique(),
            "u_mean_price": g["price"].mean(),
            "u_max_price": g["price"].max(),
            "u_online_share": (history["sales_channel_id"] == 2).groupby(history["customer_id"]).mean(),
            "u_days_since_last": (end - g["t_dat"].max()).dt.days,
            "u_days_since_first": (end - g["t_dat"].min()).dt.days,
        }
    )
    for days in (7, 28):
        feats[f"u_n_tx_{days}d"] = _recent(history, end, days).groupby("customer_id").size()
    feats[["u_n_tx_7d", "u_n_tx_28d"]] = feats[["u_n_tx_7d", "u_n_tx_28d"]].fillna(0)
    feats["u_repeat_share"] = 1.0 - feats["u_n_items"] / feats["u_n_tx"]

    cust = customers.set_index("customer_id")
    feats = feats.join(cust[["age", "FN", "Active"]].rename(columns=lambda c: f"u_{c.lower()}"), how="left")
    return feats.astype("float32")


def item_features(history: pd.DataFrame, articles: pd.DataFrame, customers: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Per-article features indexed by ``article_id``."""
    g = history.groupby("article_id")
    feats = pd.DataFrame(
        {
            "i_n_total": g.size(),
            "i_n_buyers": g["customer_id"].nunique(),
            "i_mean_price": g["price"].mean(),
            "i_days_since_first": (end - g["t_dat"].min()).dt.days,
            "i_days_since_last": (end - g["t_dat"].max()).dt.days,
        }
    )
    for days in (7, 28):
        recent = _recent(history, end, days).groupby("article_id")
        feats[f"i_n_{days}d"] = recent.size()
        feats[f"i_buyers_{days}d"] = recent["customer_id"].nunique()
    week = _recent(history, end, 7).groupby("article_id")["price"].mean()
    feats["i_price_7d_ratio"] = week / feats["i_mean_price"]
    count_cols = ["i_n_7d", "i_buyers_7d", "i_n_28d", "i_buyers_28d"]
    feats[count_cols] = feats[count_cols].fillna(0)
    # sales in the last week vs the weekly average over the last four
    feats["i_trend"] = feats["i_n_7d"] / (feats["i_n_28d"] / 4.0 + 1.0)
    feats["i_repurchase_rate"] = 1.0 - feats["i_n_buyers"] / feats["i_n_total"]

    ages = history[["customer_id", "article_id"]].merge(customers[["customer_id", "age"]], on="customer_id")
    feats["i_buyer_age"] = ages.groupby("article_id")["age"].mean()

    attrs = articles.set_index("article_id")
    for col in CATEGORICAL_COLUMNS:
        if col in attrs:
            feats[f"i_{col.removesuffix('_name')}"] = (
                attrs[col].astype("category").cat.codes.reindex(feats.index).astype("float32")
            )
    return feats.astype("float32")


def _share(history: pd.DataFrame, pairs: pd.DataFrame, attrs: pd.DataFrame, col: str) -> pd.Series:
    """Fraction of each user's purchases with the same ``col`` as the candidate."""
    h = history[["customer_id", "article_id"]].assign(v=attrs[col].reindex(history["article_id"]).to_numpy())
    counts = h.groupby(["customer_id", "v"], observed=True).size()
    totals = h.groupby("customer_id").size()
    cand = pairs[KEY].assign(v=attrs[col].reindex(pairs["article_id"]).to_numpy())
    idx = pd.MultiIndex.from_arrays([cand["customer_id"], cand["v"]])
    num = counts.reindex(idx).to_numpy(dtype="float64")
    den = totals.reindex(cand["customer_id"]).to_numpy(dtype="float64")
    return pd.Series(np.nan_to_num(num / den), index=pairs.index, dtype="float32")


def user_item_features(history: pd.DataFrame, pairs: pd.DataFrame, articles: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Features for each (customer, article) row of ``pairs``, aligned to its index."""
    bought = history.groupby(KEY).agg(ui_n_bought=("t_dat", "size"), ui_last=("t_dat", "max")).reset_index()
    out = pairs[KEY].merge(bought, on=KEY, how="left")
    out.index = pairs.index
    feats = pd.DataFrame(index=pairs.index)
    feats["ui_n_bought"] = out["ui_n_bought"].fillna(0)
    feats["ui_days_since_bought"] = (end - out["ui_last"]).dt.days
    attrs = articles.set_index("article_id")
    for col, name in (
        ("product_group_name", "ui_group_share"),
        ("product_type_name", "ui_type_share"),
        ("colour_group_name", "ui_colour_share"),
    ):
        if col in attrs:
            feats[name] = _share(history, pairs, attrs, col)
    return feats.astype("float32")


def build_features(
    merged: pd.DataFrame,
    history: pd.DataFrame,
    articles: pd.DataFrame,
    customers: pd.DataFrame,
    end: pd.Timestamp,
    items: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join user, item and user-item features onto the merged candidate table.

    Item features need the whole ``history``; pass ``items`` (the output of
    :func:`item_features` for the same arguments) to reuse them when scoring
    customers in batches. User and user-item features only read the purchases of
    the customers in ``merged``.
    """
    frame = merged.reset_index(drop=True)
    if items is None:
        items = item_features(history, articles, customers, end)
    own = history[history["customer_id"].isin(frame["customer_id"].unique())]
    users = user_features(own, customers, end)
    frame = frame.join(users, on="customer_id").join(items, on="article_id")
    frame = pd.concat([frame, user_item_features(own, frame, articles, end)], axis=1)
    frame["ui_price_ratio"] = (frame["i_mean_price"] / frame["u_mean_price"]).astype("float32")
    frame["ui_age_gap"] = (frame["u_age"] - frame["i_buyer_age"]).abs().astype("float32")
    return frame


def add_labels(frame: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """``label`` = 1 when the customer bought the article in ``target``."""
    pos = target[KEY].drop_duplicates().assign(label=np.int8(1))
    out = frame.merge(pos, on=KEY, how="left")
    out["label"] = out["label"].fillna(0).astype("int8")
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns of a week frame that are model features (ids, label and week excluded)."""
    return [c for c in frame.columns if c not in NON_FEATURES]


@dataclass
class WeekFrame:
    """Candidates with features (and labels) for one target week."""

    frame: pd.DataFrame
    truth: dict[int, list[int]]
    week_start: pd.Timestamp
    week_end: pd.Timestamp

    @property
    def features(self) -> list[str]:
        return feature_columns(self.frame)


def generate_candidates(
    sources: Sequence[CandidateSource], history: pd.DataFrame, customer_ids: Sequence[int], n: int
) -> pd.DataFrame:
    """Fit every source on ``history`` and merge their candidates for ``customer_ids``."""
    frames = []
    for src in sources:
        src.fit(history)
        frames.append(src.generate(customer_ids, n=n))
    return merge_candidates(frames)


def build_week(
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
    customers: pd.DataFrame,
    sources: Sequence[CandidateSource],
    shift_weeks: int = 0,
    per_source: int = 30,
    history_days: int | None = None,
    customer_ids: Sequence[int] | None = None,
    max_users: int | None = None,
    seed: int = 0,
) -> WeekFrame:
    """Candidates, features and labels for the week ending ``shift_weeks`` before the last date.

    ``shift_weeks=0`` is the validation week; 1, 2, ... give earlier weeks for
    training. By default the customers scored are those who bought something in
    the target week (the only ones that carry a training signal);
    ``max_users`` subsamples them to bound memory on the full dataset.
    """
    split = time_split(transactions, shift_weeks=shift_weeks, train_days=history_days)
    truth = split.ground_truth()
    users = list(truth) if customer_ids is None else [int(c) for c in customer_ids]
    if max_users is not None and len(users) > max_users:
        rng = np.random.default_rng(seed + shift_weeks)
        users = sorted(rng.choice(np.asarray(users, dtype=np.int64), size=max_users, replace=False).tolist())
        keep = set(users)
        truth = {u: v for u, v in truth.items() if u in keep}
    merged = generate_candidates(sources, split.train, users, per_source)
    frame = build_features(merged, split.train, articles, customers, split.valid_start)
    frame = add_labels(frame, split.valid)
    return WeekFrame(frame=frame, truth=truth, week_start=split.valid_start, week_end=split.valid_end)


def stack_weeks(weeks: Sequence[WeekFrame]) -> pd.DataFrame:
    """Concatenate training weeks, keeping (week, customer) groups separate.

    The same customer can appear in several weeks, so ranking groups are
    (``week``, ``customer_id``) rather than ``customer_id`` alone.
    """
    parts = []
    for i, week in enumerate(weeks):
        part = week.frame.copy()
        part.insert(0, "week", np.int16(i))
        parts.append(part)
    if not parts:
        raise ValueError("no weeks to stack")
    # columns from sources missing in some weeks become NaN, which LightGBM handles
    return pd.concat(parts, ignore_index=True)

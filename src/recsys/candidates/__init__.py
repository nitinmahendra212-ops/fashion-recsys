"""Candidate sources for the first stage.

Every source returns a DataFrame with columns
``customer_id, article_id, score, rank, source`` where ``rank`` starts at 1
within each customer. Scores are only comparable within a source; the ranker
gets them as features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CANDIDATE_COLUMNS = ["customer_id", "article_id", "score", "rank", "source"]


def recent_window(transactions: pd.DataFrame, days: int) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Rows from the last ``days`` calendar days and the last day itself.

    For empty input returns the (empty) frame and ``NaT`` so callers can fit on
    no history without special-casing it.
    """
    if transactions.empty:
        return transactions, pd.NaT
    last = transactions["t_dat"].max().normalize()
    return transactions[transactions["t_dat"] >= last - pd.Timedelta(days=days - 1)], last


def recent_seeds(
    transactions: pd.DataFrame,
    days: int = 28,
    per_user: int = 10,
    half_life_days: float = 7.0,
) -> pd.DataFrame:
    """Each customer's most recent distinct purchases with a recency weight.

    Returns ``customer_id, article_id, seed_w`` with ``seed_w`` halving every
    ``half_life_days`` before the last date in ``transactions``. Item-to-item
    sources expand these seeds into candidates.
    """
    recent, last = recent_window(transactions, days)
    if recent.empty:
        return pd.DataFrame(columns=["customer_id", "article_id", "seed_w"])
    age = (last - recent["t_dat"].dt.normalize()).dt.days.to_numpy()
    seeds = recent[["customer_id", "article_id"]].assign(seed_w=np.power(0.5, age / half_life_days))
    seeds = seeds.groupby(["customer_id", "article_id"], as_index=False)["seed_w"].max()
    seeds = seeds.sort_values(["customer_id", "seed_w", "article_id"], ascending=[True, False, True])
    return seeds.groupby("customer_id", sort=False).head(per_user).reset_index(drop=True)


def expand_seeds(seeds: pd.DataFrame, neighbours: pd.DataFrame, source: str, n: int) -> pd.DataFrame:
    """Score neighbours of each customer's seed items.

    ``neighbours`` has ``article_id, neighbour, weight``. A candidate's score is
    the sum over seeds of ``seed_w * weight``.
    """
    cands = seeds.merge(neighbours, on="article_id")
    cands["score"] = cands["seed_w"] * cands["weight"]
    scored = cands.groupby(["customer_id", "neighbour"], as_index=False)["score"].sum()
    return finalize(scored.rename(columns={"neighbour": "article_id"}), source, n)


def finalize(cands: pd.DataFrame, source: str, n: int) -> pd.DataFrame:
    """Sort by score within customer, keep the top ``n`` and add rank/source."""
    if cands.empty:
        return pd.DataFrame(
            {
                "customer_id": pd.Series(dtype="int64"),
                "article_id": pd.Series(dtype="int32"),
                "score": pd.Series(dtype="float32"),
                "rank": pd.Series(dtype="int16"),
                "source": pd.Series(dtype="object"),
            }
        )
    out = cands.sort_values(["customer_id", "score", "article_id"], ascending=[True, False, True])
    out = out.groupby("customer_id", sort=False).head(n).copy()
    out["rank"] = (out.groupby("customer_id", sort=False).cumcount() + 1).astype("int16")
    out["score"] = out["score"].astype("float32")
    out["article_id"] = out["article_id"].astype("int32")
    out["source"] = source
    return out[CANDIDATE_COLUMNS].reset_index(drop=True)


def to_recommendations(cands: pd.DataFrame, k: int = 12) -> dict[int, list[int]]:
    """Top-``k`` article ids per customer, ordered by ``rank``."""
    top = cands.sort_values(["customer_id", "rank"]).groupby("customer_id", sort=False).head(k)
    return {int(c): g.astype(int).tolist() for c, g in top.groupby("customer_id", sort=False)["article_id"]}

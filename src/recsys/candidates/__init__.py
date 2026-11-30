"""Candidate sources for the first stage.

Every source returns a DataFrame with columns
``customer_id, article_id, score, rank, source`` where ``rank`` starts at 1
within each customer. Scores are only comparable within a source; the ranker
gets them as features.
"""

from __future__ import annotations

import pandas as pd

CANDIDATE_COLUMNS = ["customer_id", "article_id", "score", "rank", "source"]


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

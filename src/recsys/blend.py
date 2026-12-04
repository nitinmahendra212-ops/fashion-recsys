"""Blend reference-image and history-based recommendations as a customer builds up purchases.

A new customer starts with nothing but a reference photo, so cold-start
recommendations are pure visual similarity. After a few purchases the history
based pipeline knows more about them than one photo does, but switching over at
a fixed count throws away a useful signal at both ends. Instead the two ranked
lists are combined with weighted reciprocal-rank fusion, where the weight on
the history list grows with the number of distinct purchases ``n``::

    w_history = n / (n + half_point)

so at ``n == half_point`` both lists count equally. Rank fusion is used instead
of mixing raw scores because the two scores are on different scales (cosine
similarity vs ranker output).

Offline, :func:`truncate_history` simulates a customer at ``n`` purchases by
keeping only their ``n`` most recent distinct articles in the training data.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from recsys.baselines import Recommendations


def history_weight(n_interactions: int, half_point: float = 3.0) -> float:
    """Weight of the history list after ``n_interactions`` distinct purchases, in [0, 1)."""
    if n_interactions <= 0:
        return 0.0
    if half_point <= 0:
        return 1.0
    return float(n_interactions) / (n_interactions + half_point)


def rank_fusion(
    ranked_lists: Sequence[tuple[Sequence[int], float]], k: int = 12, offset: float = 10.0
) -> list[int]:
    """Weighted reciprocal-rank fusion: ``score(a) = sum_i w_i / (offset + rank_i(a))``.

    ``offset`` flattens the gap between the first few positions so that a
    single list does not dominate just by being first. Lists with zero weight
    are ignored; ties go to the item seen first.
    """
    scores: dict[int, float] = {}
    order: dict[int, int] = {}
    for items, weight in ranked_lists:
        if weight <= 0:
            continue
        for rank, item in enumerate(items, start=1):
            item = int(item)
            scores[item] = scores.get(item, 0.0) + weight / (offset + rank)
            order.setdefault(item, len(order))
    ranked = sorted(scores, key=lambda a: (-scores[a], order[a]))
    return ranked[:k]


def blend(
    image_items: Sequence[int],
    history_items: Sequence[int],
    n_interactions: int,
    k: int = 12,
    half_point: float = 3.0,
    offset: float = 10.0,
) -> list[int]:
    """Blend one customer's image-based and history-based lists."""
    w = history_weight(n_interactions, half_point)
    if not history_items:
        w = 0.0
    if not image_items:
        w = 1.0
    return rank_fusion([(image_items, 1.0 - w), (history_items, w)], k=k, offset=offset)


def blend_recommendations(
    image_recs: Mapping[int, Sequence[int]],
    history_recs: Mapping[int, Sequence[int]],
    n_interactions: Mapping[int, int],
    k: int = 12,
    half_point: float = 3.0,
    offset: float = 10.0,
) -> Recommendations:
    """Blend for every customer in either mapping."""
    customers = list(dict.fromkeys([*image_recs, *history_recs]))
    return {
        int(c): blend(
            image_recs.get(c, []), history_recs.get(c, []), int(n_interactions.get(c, 0)), k, half_point, offset
        )
        for c in customers
    }


def fused_candidate_order(merged: pd.DataFrame, k: int = 50, offset: float = 10.0) -> Recommendations:
    """Order merged candidates by reciprocal-rank fusion over their source ranks.

    A ranker-free history list: useful for offline comparisons where training
    a ranker per simulated history length would be too slow.
    """
    rank_cols = [c for c in merged.columns if c.endswith("_rank") and c != "best_rank"]
    if merged.empty or not rank_cols:
        return {}
    score = (1.0 / (offset + merged[rank_cols])).fillna(0.0).sum(axis=1)
    ranked = merged[["customer_id", "article_id"]].assign(score=score.to_numpy())
    ranked = ranked.sort_values(["customer_id", "score", "article_id"], ascending=[True, False, True])
    ranked = ranked.groupby("customer_id", sort=False).head(k)
    return {int(c): g.astype(int).tolist() for c, g in ranked.groupby("customer_id", sort=False)["article_id"]}


def interaction_counts(transactions: pd.DataFrame) -> dict[int, int]:
    """Distinct articles bought per customer."""
    if transactions.empty:
        return {}
    counts = transactions.drop_duplicates(["customer_id", "article_id"]).groupby("customer_id").size()
    return {int(c): int(n) for c, n in counts.items()}


def truncate_history(transactions: pd.DataFrame, customer_ids: Iterable[int], n: int) -> pd.DataFrame:
    """Keep only the ``n`` most recent distinct articles for the given customers.

    All rows of a kept article stay (repeat purchases are part of the signal);
    other customers are untouched, so item statistics barely move.
    """
    target = np.asarray(list(customer_ids), dtype=np.int64)
    mask = transactions["customer_id"].isin(target).to_numpy()
    if n <= 0:
        return transactions[~mask]
    mine = transactions[mask]
    last_seen = mine.groupby(["customer_id", "article_id"], as_index=False)["t_dat"].max()
    last_seen = last_seen.sort_values(["customer_id", "t_dat", "article_id"], ascending=[True, False, True])
    keep = last_seen.groupby("customer_id", sort=False).head(n)[["customer_id", "article_id"]]
    kept = mine.merge(keep, on=["customer_id", "article_id"], how="inner")
    out = pd.concat([transactions[~mask], kept], ignore_index=True)
    return out.sort_values("t_dat", kind="stable").reset_index(drop=True)

"""Ranking metrics for top-k recommendation.

``map_at_k`` follows the Kaggle competition definition: AP is normalised by
``min(len(actual), k)`` and the mean is taken over users that have at least one
ground-truth item. Users with no predictions score 0. Repeated predictions only
count once, at their first position.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

Recs = Mapping[int, Sequence[int]]


def _dedup(predicted: Sequence[int], k: int) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for p in predicted:
        if p not in seen:
            seen.add(p)
            out.append(p)
            if len(out) == k:
                break
    return out


def ap_at_k(actual: Sequence[int], predicted: Sequence[int], k: int = 12) -> float:
    """Average precision at k for one customer (Kaggle MAP@12 definition, duplicates ignored)."""
    if not actual:
        return 0.0
    truth = set(actual)
    hits = 0
    score = 0.0
    for i, p in enumerate(_dedup(predicted, k)):
        if p in truth:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(truth), k)


def recall_at_k(actual: Sequence[int], predicted: Sequence[int], k: int = 12) -> float:
    """Share of the customer's purchased items found in the top k."""
    if not actual:
        return 0.0
    truth = set(actual)
    return len(truth.intersection(_dedup(predicted, k))) / len(truth)


def ndcg_at_k(actual: Sequence[int], predicted: Sequence[int], k: int = 12) -> float:
    """Binary-relevance NDCG at k for one customer."""
    if not actual:
        return 0.0
    truth = set(actual)
    gains = [1.0 / np.log2(i + 2) for i, p in enumerate(_dedup(predicted, k)) if p in truth]
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(truth), k)))
    return float(sum(gains) / ideal)


def _mean_over_truth(fn, truth: Recs, preds: Recs, k: int) -> float:
    users = [u for u, items in truth.items() if len(items) > 0]
    if not users:
        return 0.0
    return float(np.mean([fn(truth[u], preds.get(u, ()), k) for u in users]))


def map_at_k(truth: Recs, preds: Recs, k: int = 12) -> float:
    """MAP@k over customers in ``truth``; customers without predictions score 0."""
    return _mean_over_truth(ap_at_k, truth, preds, k)


def mean_recall_at_k(truth: Recs, preds: Recs, k: int = 12) -> float:
    """Mean recall@k over customers in ``truth``."""
    return _mean_over_truth(recall_at_k, truth, preds, k)


def mean_ndcg_at_k(truth: Recs, preds: Recs, k: int = 12) -> float:
    """Mean NDCG@k over customers in ``truth``."""
    return _mean_over_truth(ndcg_at_k, truth, preds, k)


def evaluate(truth: Recs, preds: Recs, k: int = 12) -> dict[str, float]:
    """MAP, recall and NDCG at k, number of users and prediction coverage."""
    covered = [u in preds and len(preds[u]) > 0 for u, v in truth.items() if v]
    return {
        f"map@{k}": map_at_k(truth, preds, k),
        f"recall@{k}": mean_recall_at_k(truth, preds, k),
        f"ndcg@{k}": mean_ndcg_at_k(truth, preds, k),
        "users": float(len(covered)),
        "coverage": float(np.mean(covered)) if covered else 0.0,
    }

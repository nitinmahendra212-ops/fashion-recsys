"""Break metrics down by how active a customer was before the validation week.

A single MAP@12 hides where a model wins. Repurchase-style models only help
customers with history, while popularity and image candidates carry the cold
and light users. Bucketing customers by their number of training purchases
makes that visible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from recsys.metrics import Recs, evaluate

DEFAULT_EDGES: tuple[int, ...] = (1, 5, 20)


def bucket_labels(edges: Sequence[int] = DEFAULT_EDGES) -> list[str]:
    """Labels for the buckets defined by ``edges``, e.g. ``0``, ``1-4``, ``5-19``, ``20+``."""
    if not edges or list(edges) != sorted(set(edges)) or edges[0] < 1:
        raise ValueError("edges must be strictly increasing positive integers")
    labels = ["0"] if edges[0] == 1 else [f"0-{edges[0] - 1}"]
    for lo, hi in zip(edges, edges[1:], strict=False):
        labels.append(str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}")
    labels.append(f"{edges[-1]}+")
    return labels


def activity_segments(
    train: pd.DataFrame,
    users: Sequence[int],
    edges: Sequence[int] = DEFAULT_EDGES,
) -> dict[int, str]:
    """Map each user to a bucket of their purchase count in ``train``.

    Counts are transaction rows, so buying the same article twice counts twice,
    which matches how repurchase signals are built.
    """
    labels = bucket_labels(edges)
    counts = train["customer_id"].value_counts()
    bins = [0, *edges, float("inf")]
    n = pd.Series([int(counts.get(u, 0)) for u in users], index=list(users), dtype="int64")
    cats = pd.cut(n, bins=bins, right=False, labels=labels)
    return {int(u): str(c) for u, c in cats.items()}


def evaluate_by_segment(
    truth: Recs,
    preds: Recs,
    segments: Mapping[int, str],
    k: int = 12,
) -> dict[str, dict[str, float]]:
    """Run :func:`recsys.metrics.evaluate` separately for each segment.

    Users in ``truth`` without a segment go to ``"unknown"``. Segments with no
    users in ``truth`` are left out.
    """
    groups: dict[str, dict[int, Sequence[int]]] = {}
    for u, items in truth.items():
        groups.setdefault(segments.get(u, "unknown"), {})[u] = items
    return {label: evaluate(g, preds, k) for label, g in groups.items()}


def format_segment_table(by_model: Mapping[str, Mapping[str, Mapping[str, float]]], k: int = 12) -> str:
    """Markdown table of MAP@k per model (rows) and segment (columns), with user counts."""
    seen: dict[str, float] = {}
    for segs in by_model.values():
        for label, m in segs.items():
            seen.setdefault(label, m.get("users", 0.0))
    order = sorted(seen, key=_segment_sort_key)
    header = "| Model | " + " | ".join(f"{s} ({int(seen[s])})" for s in order) + " |"
    lines = [header, "|---|" + "---|" * len(order)]
    for name, segs in by_model.items():
        cells = [f"{segs[s][f'map@{k}']:.4f}" if s in segs else "-" for s in order]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _segment_sort_key(label: str) -> tuple[int, str]:
    head = label.split("-")[0].rstrip("+")
    return (int(head), label) if head.isdigit() else (10**9, label)

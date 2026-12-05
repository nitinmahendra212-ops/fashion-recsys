"""Merge candidate sources and measure how much of the validation week they cover.

The ranker can only reorder what the candidate stage returns, so the recall of
the merged candidate set is the ceiling for the whole pipeline. The merged table
is wide: one row per (customer, article) with each source's score and rank as
columns (NaN when the source did not return the pair), which feeds straight
into the ranking features.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

KEY = ["customer_id", "article_id"]


def merge_candidates(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Outer-join candidate frames from several sources on (customer, article).

    Output columns: ``customer_id, article_id``, then ``<source>_score`` and
    ``<source>_rank`` per source, ``n_sources`` and ``best_rank``.
    """
    merged: pd.DataFrame | None = None
    sources: list[str] = []
    for frame in frames:
        if frame.empty:
            continue
        names = frame["source"].unique()
        if len(names) != 1:
            raise ValueError("each frame must come from a single source")
        src = str(names[0])
        if src in sources:
            raise ValueError(f"duplicate source {src!r}")
        sources.append(src)
        part = frame[KEY + ["score", "rank"]].rename(columns={"score": f"{src}_score", "rank": f"{src}_rank"})
        merged = part if merged is None else merged.merge(part, on=KEY, how="outer")
    if merged is None:
        return pd.DataFrame(
            {
                "customer_id": pd.Series(dtype="int64"),
                "article_id": pd.Series(dtype="int32"),
                "n_sources": pd.Series(dtype="int8"),
                "best_rank": pd.Series(dtype="float32"),
            }
        )
    rank_cols = [f"{s}_rank" for s in sources]
    for col in rank_cols:
        merged[col] = merged[col].astype("float32")
    merged["n_sources"] = merged[rank_cols].notna().sum(axis=1).astype("int8")
    merged["best_rank"] = merged[rank_cols].min(axis=1).astype("float32")
    merged = merged.sort_values(["customer_id", "best_rank", "article_id"]).reset_index(drop=True)
    return merged


def sources_in(merged: pd.DataFrame) -> list[str]:
    """Names of the candidate sources present in a merged frame."""
    return [c[: -len("_rank")] for c in merged.columns if c.endswith("_rank") and c != "best_rank"]


def _recall(pairs: pd.DataFrame, truth_pairs: pd.DataFrame, truth_sizes: pd.Series) -> float:
    hits = truth_pairs.merge(pairs[KEY].drop_duplicates(), on=KEY).groupby("customer_id").size()
    per_user = hits.reindex(truth_sizes.index, fill_value=0) / truth_sizes
    return float(per_user.mean()) if len(per_user) else 0.0


def candidate_recall_report(
    merged: pd.DataFrame,
    truth: Mapping[int, Sequence[int]],
    cutoffs: Sequence[int] = (12, 50, 100, 200),
) -> dict[str, Any]:
    """Recall of each source and of the union, averaged over validation customers.

    ``union_recall_at`` keeps each customer's top ``n`` merged candidates by
    ``best_rank``, which shows how many candidates per user are worth scoring.
    """
    truth_pairs = pd.DataFrame(
        [(int(c), int(a)) for c, items in truth.items() for a in dict.fromkeys(items)], columns=KEY
    )
    truth_sizes = truth_pairs.groupby("customer_id").size()
    users = pd.Index(truth_sizes.index)
    in_truth = merged[merged["customer_id"].isin(users)]

    per_source: dict[str, dict[str, float]] = {}
    for src in sources_in(merged):
        rows = in_truth[in_truth[f"{src}_rank"].notna()]
        per_source[src] = {
            "recall": round(_recall(rows, truth_pairs, truth_sizes), 4),
            "users_covered": round(float(rows["customer_id"].nunique() / max(len(users), 1)), 4),
            "avg_candidates": round(float(rows.groupby("customer_id").size().mean()) if len(rows) else 0.0, 1),
        }

    ranked = in_truth.sort_values(["customer_id", "best_rank", "n_sources"], ascending=[True, True, False])
    at: dict[str, float] = {}
    for n in cutoffs:
        top = ranked.groupby("customer_id", sort=False).head(n)
        at[str(n)] = round(_recall(top, truth_pairs, truth_sizes), 4)

    per_user = in_truth.groupby("customer_id").size()
    return {
        "users": int(len(users)),
        "sources": per_source,
        "union_recall": round(_recall(in_truth, truth_pairs, truth_sizes), 4),
        "union_recall_at": at,
        "avg_candidates_per_user": round(float(per_user.reindex(users, fill_value=0).mean()), 1),
        "share_multi_source": round(float((in_truth["n_sources"] > 1).mean()) if len(in_truth) else 0.0, 4),
        "positive_rate": round(
            float(len(truth_pairs.merge(in_truth[KEY], on=KEY)) / max(len(in_truth), 1)), 5
        ),
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Markdown table for a ``candidate_recall_report`` result."""
    lines = ["| Source | Recall | Users covered | Avg candidates |", "|---|---|---|---|"]
    for src, m in report["sources"].items():
        lines.append(f"| {src} | {m['recall']:.4f} | {m['users_covered']:.3f} | {m['avg_candidates']:.1f} |")
    lines.append(f"| union | {report['union_recall']:.4f} | | {report['avg_candidates_per_user']:.1f} |")
    at = ", ".join(f"@{n}: {r:.4f}" for n, r in report["union_recall_at"].items())
    lines.append("")
    lines.append(f"union recall by best rank {at}")
    return "\n".join(lines)

"""Run recommenders against a validation week and collect metrics."""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from recsys.baselines import Recommender
from recsys.metrics import evaluate
from recsys.split import TimeSplit


@dataclass
class RunResult:
    """Metrics and timings for one recommender on the validation week."""

    name: str
    metrics: dict[str, float]
    fit_seconds: float
    predict_seconds: float


@dataclass
class Report:
    """All runs on one split, plus the split's size and dates."""

    valid_start: str
    valid_end: str
    train_rows: int
    valid_rows: int
    valid_users: int
    k: int
    runs: list[RunResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_recommenders(split: TimeSplit, recommenders: Sequence[Recommender], k: int = 12) -> Report:
    """Fit each recommender on ``split.train`` and score it on ``split.valid``."""
    truth = split.ground_truth()
    users = list(truth)
    report = Report(
        valid_start=str(split.valid_start.date()),
        valid_end=str(split.valid_end.date()),
        train_rows=len(split.train),
        valid_rows=len(split.valid),
        valid_users=len(users),
        k=k,
    )
    for rec in recommenders:
        t0 = time.perf_counter()
        rec.fit(split.train)
        t1 = time.perf_counter()
        preds = rec.recommend(users, k=k)
        t2 = time.perf_counter()
        report.runs.append(RunResult(rec.name, evaluate(truth, preds, k), round(t1 - t0, 3), round(t2 - t1, 3)))
    return report


def hardware_info() -> dict[str, Any]:
    """Platform, CPU count and RAM, stored with every results file."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        info["ram_gb"] = round(pages / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return info


def write_json(payload: dict[str, Any], path: Path | str) -> Path:
    """Write ``payload`` as indented JSON, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return out


def format_table(report: Report) -> str:
    """Markdown table of the runs in a report."""
    k = report.k
    lines = [f"| Model | MAP@{k} | Recall@{k} | NDCG@{k} |", "|---|---|---|---|"]
    for r in report.runs:
        m = r.metrics
        lines.append(f"| {r.name} | {m[f'map@{k}']:.4f} | {m[f'recall@{k}']:.4f} | {m[f'ndcg@{k}']:.4f} |")
    return "\n".join(lines)

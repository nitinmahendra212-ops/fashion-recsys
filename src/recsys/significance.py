"""Paired bootstrap for comparing two recommenders on the same customers.

Most customers score 0 on MAP@12 under any model, so small differences in the
mean are easy to over-read. Resampling customers and looking at the spread of
the per-customer difference shows whether a gain is larger than the noise in
the validation week.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from recsys.metrics import Recs, ap_at_k

UserMetric = Callable[[Sequence[int], Sequence[int], int], float]


@dataclass(frozen=True)
class PairedComparison:
    """Mean difference ``a - b`` with a percentile bootstrap interval."""

    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    users: int

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0

    def to_dict(self) -> dict[str, float | int | bool]:
        return {**asdict(self), "significant": self.significant}


def user_scores(truth: Recs, preds: Recs, k: int = 12, metric: UserMetric = ap_at_k) -> np.ndarray:
    """Metric per customer, in ``truth`` order, skipping customers without ground truth."""
    return np.array([metric(items, preds.get(u, ()), k) for u, items in truth.items() if len(items) > 0], dtype="float64")


def bootstrap_means(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Means of ``n_boot`` resamples of ``values`` drawn with replacement.

    Zeros do not change a resample's sum, so only the number of non-zero draws
    (binomial) and their values are sampled. With mostly-zero differences this
    is much cheaper than indexing the full array every time.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    n = len(values)
    if n == 0:
        raise ValueError("values is empty")
    nonzero = values[values != 0]
    if len(nonzero) == 0:
        return np.zeros(n_boot)
    rng = np.random.default_rng(seed)
    counts = rng.binomial(n, len(nonzero) / n, size=n_boot)
    return np.array([rng.choice(nonzero, size=c).sum() / n for c in counts])


def paired_bootstrap(
    truth: Recs,
    preds_a: Recs,
    preds_b: Recs,
    k: int = 12,
    metric: UserMetric = ap_at_k,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedComparison:
    """Compare two sets of recommendations for the customers in ``truth``.

    The interval covers sampling of customers within this week only; it says
    nothing about variation between weeks or between training seeds.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    a = user_scores(truth, preds_a, k, metric)
    b = user_scores(truth, preds_b, k, metric)
    if len(a) == 0:
        raise ValueError("truth has no customer with ground-truth items")
    tail = (1 - confidence) / 2
    low, high = np.quantile(bootstrap_means(a - b, n_boot, seed), [tail, 1 - tail])
    return PairedComparison(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=float((a - b).mean()),
        ci_low=float(low),
        ci_high=float(high),
        users=len(a),
    )


def compare_to_references(
    truth: Recs, preds: Recs, references: Mapping[str, Recs], k: int = 12, n_boot: int = 1000
) -> dict[str, dict[str, float | int | bool]]:
    """MAP@k of ``preds`` against each reference model, ready for a results file."""
    return {name: paired_bootstrap(truth, preds, ref, k=k, n_boot=n_boot).to_dict() for name, ref in references.items()}

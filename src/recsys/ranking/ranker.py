"""LightGBM LambdaRank over the candidate table.

Each (week, customer) is one query. Queries without a single positive carry no
gradient for a pairwise/listwise objective, so they are dropped from training.
Customers the candidate stage could not cover are filled with the most popular
recent items at prediction time, so every validation customer gets ``k`` items.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.metrics import evaluate
from recsys.ranking.features import feature_columns

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [12],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "lambdarank_truncation_level": 20,
    "verbosity": -1,
    "seed": 0,
}


def _group_keys(frame: pd.DataFrame) -> list[str]:
    return ["week", "customer_id"] if "week" in frame.columns else ["customer_id"]


def drop_queries_without_positives(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove (week, customer) groups with no positive label; they carry no ranking signal."""
    keys = _group_keys(frame)
    has_pos = frame.groupby(keys, sort=False)["label"].transform("max") > 0
    return frame[has_pos]


def to_lgb_dataset(frame: pd.DataFrame, features: Sequence[str], reference: lgb.Dataset | None = None) -> lgb.Dataset:
    """Sort by query and build a ``lgb.Dataset`` with group sizes."""
    keys = _group_keys(frame)
    frame = frame.sort_values(keys, kind="stable")
    groups = frame.groupby(keys, sort=False).size().to_numpy()
    return lgb.Dataset(
        frame.reindex(columns=list(features)),
        label=frame["label"].to_numpy(),
        group=groups,
        reference=reference,
        free_raw_data=False,
    )


def top_k(frame: pd.DataFrame, scores: np.ndarray, k: int = 12) -> dict[int, list[int]]:
    """Top ``k`` articles per customer by score (ties broken by article id)."""
    ranked = frame[["customer_id", "article_id"]].assign(score=scores)
    ranked = ranked.sort_values(["customer_id", "score", "article_id"], ascending=[True, False, True])
    ranked = ranked.groupby("customer_id", sort=False).head(k)
    return {int(c): g.astype(int).tolist() for c, g in ranked.groupby("customer_id", sort=False)["article_id"]}


def fill_with_popular(
    recs: Mapping[int, Sequence[int]], customer_ids: Sequence[int], popular: Sequence[int], k: int = 12
) -> dict[int, list[int]]:
    """Pad each customer's list to ``k`` with popular items they don't already have."""
    out: dict[int, list[int]] = {}
    for c in customer_ids:
        items = list(recs.get(int(c), []))[:k]
        seen = set(items)
        for p in popular:
            if len(items) >= k:
                break
            if p not in seen:
                items.append(int(p))
                seen.add(p)
        out[int(c)] = items
    return out


@dataclass
class LambdaRanker:
    """LightGBM LambdaRank over candidate features, grouped by week and customer."""

    params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    num_boost_round: int = 500
    early_stopping_rounds: int | None = 50
    features: list[str] = field(default_factory=list)
    booster: lgb.Booster | None = None
    best_iteration: int = 0
    history: dict[str, list[float]] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None) -> LambdaRanker:
        """Train on ``train``; ``valid`` (with labels) drives early stopping."""
        self.features = feature_columns(train)
        train = drop_queries_without_positives(train)
        if train.empty:
            raise ValueError("no training query has a positive label")
        dtrain = to_lgb_dataset(train, self.features)
        sets, names = [dtrain], ["train"]
        callbacks: list[Any] = []
        evals: dict[str, Any] = {}
        if valid is not None:
            valid = drop_queries_without_positives(valid)
            if not valid.empty:
                sets.append(to_lgb_dataset(valid, self.features, reference=dtrain))
                names.append("valid")
                if self.early_stopping_rounds:
                    callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        callbacks.append(lgb.record_evaluation(evals))
        self.booster = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=sets,
            valid_names=names,
            callbacks=callbacks,
        )
        self.best_iteration = int(self.booster.best_iteration or self.booster.current_iteration())
        self.history = {f"{name}_{m}": [float(x) for x in v] for name, d in evals.items() for m, v in d.items()}
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("call fit first")
        x = frame.reindex(columns=self.features)
        return self.booster.predict(x, num_iteration=self.best_iteration or None)

    def recommend(
        self,
        frame: pd.DataFrame,
        customer_ids: Sequence[int] | None = None,
        popular: Sequence[int] = (),
        k: int = 12,
    ) -> dict[int, list[int]]:
        recs = top_k(frame, self.predict(frame), k)
        if customer_ids is None:
            return recs
        return fill_with_popular(recs, customer_ids, popular, k)

    def evaluate(
        self, frame: pd.DataFrame, truth: Mapping[int, Sequence[int]], popular: Sequence[int] = (), k: int = 12
    ) -> dict[str, float]:
        return evaluate(truth, self.recommend(frame, list(truth), popular, k), k)

    def save(self, path: Path | str) -> Path:
        if self.booster is None:
            raise RuntimeError("call fit first")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(out), num_iteration=self.best_iteration or None)
        return out

    @classmethod
    def load(cls, path: Path | str) -> LambdaRanker:
        booster = lgb.Booster(model_file=str(path))
        return cls(booster=booster, features=booster.feature_name(), best_iteration=0)


def candidate_order_scores(frame: pd.DataFrame) -> np.ndarray:
    """Score that reproduces the candidate stage's own order (for comparison)."""
    return -(frame["best_rank"].to_numpy(dtype="float64") - frame["n_sources"].to_numpy(dtype="float64") * 1e-3)

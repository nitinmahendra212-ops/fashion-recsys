"""Hyperparameter search for the ranker with Optuna.

The objective is MAP@12 on a held-out *training* week (the one just before
validation), never on the validation week itself, so the reported validation
numbers stay untouched by the search. Each trial early-stops on the same week,
so the best iteration count comes out of the search too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import optuna
import pandas as pd

from recsys.ranking.ranker import DEFAULT_PARAMS, LambdaRanker


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """Optuna search space for the LambdaRank parameters."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 500, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        "lambdarank_truncation_level": trial.suggest_int("lambdarank_truncation_level", 12, 60),
    }


@dataclass
class TuningResult:
    """Best parameters and holdout MAP from an Optuna study, plus every trial."""

    best_params: dict[str, Any]
    best_value: float
    best_iteration: int
    trials: list[dict[str, Any]]


def tune_ranker(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    holdout_truth: Mapping[int, Sequence[int]],
    popular: Sequence[int] = (),
    n_trials: int = 30,
    num_boost_round: int = 500,
    base_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    seed: int = 0,
) -> TuningResult:
    """Search LightGBM params maximising MAP@12 on ``holdout``.

    ``holdout`` is a labelled week frame; ``holdout_truth`` its full ground
    truth, so customers without candidates still count as misses.
    """
    base = {**DEFAULT_PARAMS, **(base_params or {})}
    iterations: dict[int, int] = {}

    def objective(trial: optuna.Trial) -> float:
        model = LambdaRanker(params={**base, **suggest_params(trial)}, num_boost_round=num_boost_round)
        model.fit(train, holdout)
        iterations[trial.number] = model.best_iteration
        trial.set_user_attr("best_iteration", model.best_iteration)
        return model.evaluate(holdout, holdout_truth, popular)["map@12"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    trials = [
        {"number": t.number, "value": t.value, "params": t.params, "best_iteration": t.user_attrs.get("best_iteration")}
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    best = study.best_trial
    return TuningResult(
        best_params=dict(best.params),
        best_value=float(best.value),
        best_iteration=iterations[best.number],
        trials=trials,
    )

import pytest

optuna = pytest.importorskip("optuna")

from recsys.candidates.repurchase import RepurchaseCandidates  # noqa: E402
from recsys.candidates.trending import SegmentTrendingCandidates  # noqa: E402
from recsys.ranking.features import build_week, stack_weeks  # noqa: E402
from recsys.ranking.ranker import DEFAULT_PARAMS  # noqa: E402
from recsys.ranking.tune import suggest_params, tune_ranker  # noqa: E402


def test_suggest_params_in_range():
    trial = optuna.trial.FixedTrial(
        {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.9,
            "lambda_l2": 1.0,
            "lambdarank_truncation_level": 20,
        }
    )
    params = suggest_params(trial)
    assert set(params) <= set(DEFAULT_PARAMS)


def test_tune_ranker_runs(sample):
    sources = [RepurchaseCandidates(), SegmentTrendingCandidates(sample.customers)]
    args = (sample.transactions, sample.articles, sample.customers, sources)
    holdout = build_week(*args, shift_weeks=1, per_source=20)
    train = stack_weeks([build_week(*args, shift_weeks=w, per_source=20) for w in (2, 3)])
    result = tune_ranker(train, holdout.frame, holdout.truth, n_trials=3, num_boost_round=30, base_params={"min_data_in_leaf": 5})
    assert len(result.trials) == 3
    assert 0.0 <= result.best_value <= 1.0
    assert result.best_value == max(t["value"] for t in result.trials)
    assert 1 <= result.best_iteration <= 30
    assert "learning_rate" in result.best_params

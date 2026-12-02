import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from recsys.ranking.explain import feature_importance, plot_importance, shap_importance, shap_values


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    n = 600
    x = pd.DataFrame({"signal": rng.normal(size=n), "anti": rng.normal(size=n), "noise": rng.normal(size=n)})
    x.loc[rng.choice(n, 30, replace=False), "noise"] = np.nan
    y = (x["signal"] - 0.5 * x["anti"] + 0.1 * rng.normal(size=n) > 0).astype(int)
    groups = np.full(n // 10, 10)
    ds = lgb.Dataset(x, label=y, group=groups)
    params = {"objective": "lambdarank", "verbosity": -1, "min_data_in_leaf": 5, "num_leaves": 7}
    return lgb.train(params, ds, num_boost_round=30), x


def test_feature_importance(model):
    booster, _ = model
    imp = feature_importance(booster)
    assert imp["feature"].iloc[0] == "signal"
    assert imp["gain"].sum() == pytest.approx(1.0)


def test_shap_values_sum_to_prediction(model):
    booster, x = model
    sv = shap_values(booster, x.head(20))
    bias = booster.predict(x.head(20), pred_contrib=True)[:, -1]
    np.testing.assert_allclose(sv.sum(axis=1) + bias, booster.predict(x.head(20)), rtol=1e-5, atol=1e-6)


def test_shap_importance_direction(model):
    booster, x = model
    imp = shap_importance(booster, x, max_rows=300).set_index("feature")
    assert imp["mean_abs_shap"].idxmax() == "signal"
    assert imp.loc["signal", "direction"] > 0.5
    assert imp.loc["anti", "direction"] < -0.5


def test_plot_importance(model, tmp_path):
    pytest.importorskip("matplotlib")
    booster, x = model
    imp = feature_importance(booster).merge(shap_importance(booster, x), on="feature")
    out = plot_importance(imp, tmp_path / "imp.png")
    assert out.exists() and out.stat().st_size > 0

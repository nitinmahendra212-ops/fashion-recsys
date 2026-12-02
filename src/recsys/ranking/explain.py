"""Feature importance for the ranker: LightGBM gain/split counts and SHAP values.

SHAP values come from LightGBM itself (``pred_contrib=True`` runs TreeSHAP),
so the ``shap`` package is not needed. For a ranking model they explain the
raw score, which is what orders the candidates within a customer.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def feature_importance(booster: lgb.Booster) -> pd.DataFrame:
    """Total gain (normalised to sum to 1) and split count per feature, sorted by gain."""
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    total = gain.sum() or 1.0
    df = pd.DataFrame({"feature": booster.feature_name(), "gain": gain / total, "splits": split})
    return df.sort_values(["gain", "feature"], ascending=[False, True]).reset_index(drop=True)


def shap_values(booster: lgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """Per-row SHAP values, shape ``(n_rows, n_features)``; the bias column is dropped."""
    contrib = booster.predict(x[booster.feature_name()], pred_contrib=True)
    return np.asarray(contrib)[:, :-1]


def shap_importance(booster: lgb.Booster, x: pd.DataFrame, max_rows: int | None = 50_000, seed: int = 0) -> pd.DataFrame:
    """Mean |SHAP| per feature, plus the correlation between feature value and SHAP value.

    ``direction`` > 0 means higher values of the feature push the score up.
    Rows are subsampled to ``max_rows`` since TreeSHAP is the slow part.
    """
    if max_rows is not None and len(x) > max_rows:
        x = x.sample(max_rows, random_state=seed)
    names = booster.feature_name()
    values = shap_values(booster, x)
    feats = x[names].to_numpy(dtype="float64")
    direction = []
    for j in range(len(names)):
        col, sv = feats[:, j], values[:, j]
        ok = ~np.isnan(col)
        if ok.sum() < 3 or np.std(col[ok]) == 0 or np.std(sv[ok]) == 0:
            direction.append(0.0)
        else:
            direction.append(float(np.corrcoef(col[ok], sv[ok])[0, 1]))
    return pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0), "direction": direction})


def plot_importance(importance: pd.DataFrame, path: Path | str, top: int = 20) -> Path:
    """Horizontal bar chart of mean |SHAP| (or gain if SHAP is missing)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = "mean_abs_shap" if "mean_abs_shap" in importance else "gain"
    df = importance.sort_values(col, ascending=False).head(top).iloc[::-1]
    colours = ["#3b6ea5" if d >= 0 else "#c0504d" for d in df.get("direction", pd.Series(0, index=df.index))]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(df) + 1.2))
    ax.barh(df["feature"], df[col], color=colours)
    ax.set_xlabel("mean |SHAP|" if col == "mean_abs_shap" else "gain share")
    ax.set_title("Ranker feature importance (blue: higher value raises score)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out

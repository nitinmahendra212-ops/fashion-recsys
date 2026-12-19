import importlib.util
import json
from pathlib import Path

import pytest

from recsys.report import (
    END_MARKER,
    MISSING,
    START_MARKER,
    candidate_table,
    coldstart_table,
    comparison_table,
    dig,
    diversity_table,
    load_results,
    main_table,
    make_plots,
    results_markdown,
    update_readme,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

M = {"map@12": 0.025, "recall@12": 0.05, "ndcg@12": 0.03}


def _results() -> dict:
    return {
        "baselines": {
            "dataset": "hm-personalized-fashion",
            "dataset_size": {"transactions": 31_788_324},
            "valid_start": "2020-09-16",
            "valid_end": "2020-09-22",
            "runs": [
                {"name": "popularity_global", "metrics": {"map@12": 0.002, "recall@12": 0.006, "ndcg@12": 0.004}},
                {"name": "popularity_7d", "metrics": M},
            ],
            "total_seconds": 120.0,
            "hardware": {"cpu_count": 8, "ram_gb": 16.0},
        },
        "candidates": {
            "dataset": "synthetic",
            "sources": {"cooc": {"recall": 0.2, "avg_candidates": 40.0}, "image": {"recall": 0.1, "avg_candidates": 45.0}},
            "union_recall": 0.3,
            "avg_candidates_per_user": 80.0,
        },
        "coldstart": {
            "runs": [
                {"name": "popularity_7d", "map@12": 0.01, "recall@12": 0.02},
                {"name": "image", "popularity_weight": 0.0, "max_per_product": 0, "map@12": 0.003, "recall@12": 0.01},
                {"name": "image", "popularity_weight": 0.2, "max_per_product": 1, "map@12": 0.02, "recall@12": 0.04},
                {"name": "image", "popularity_weight": 0.5, "max_per_product": 1, "map@12": 0.015, "recall@12": 0.05},
            ]
        },
        "blend": {
            "runs": [
                {"n": n, "image": {"map@12": 0.01}, "history": {"map@12": 0.005 * n}, "blend_h3": {"map@12": 0.012}}
                for n in (0, 1, 3, 10)
            ]
        },
        "feature_importance": {
            "features": [
                {"feature": "a", "gain": 0.1, "mean_abs_shap": 0.01, "direction": -0.3},
                {"feature": "b", "gain": 0.5, "mean_abs_shap": 0.2, "direction": 0.6},
            ]
        },
    }


def test_dig():
    data = {"a": {"b": [1, {"c": 2}]}}
    assert dig(data, "a", "b", 1, "c") == 2
    assert dig(data, "a", "x") is None
    assert dig(data, "a", "b", 5) is None
    assert dig(None, "a") is None


def test_load_results_skips_bad_files(tmp_path):
    (tmp_path / "baselines.json").write_text(json.dumps({"runs": []}))
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "list.json").write_text("[1, 2]")
    assert list(load_results(tmp_path)) == ["baselines"]
    assert load_results(tmp_path / "missing") == {}


def test_main_table_fills_known_rows_and_marks_missing():
    lines = main_table(_results()).splitlines()
    assert lines[0].startswith("| Model")
    assert "| Popularity (last week) | 0.0250 | 0.0500 | 0.0300 |" in lines
    ranker = next(line for line in lines if line.startswith("| Candidates + LightGBM"))
    assert ranker.count(MISSING) == 3


def test_candidate_table_falls_back_to_candidates_union():
    text = candidate_table(_results())
    assert "| cooc | 0.200 | 40.0 |" in text
    assert "| union (without sasrec) | 0.300 | 80.0 |" in text
    assert f"| sasrec | {MISSING} | {MISSING} |" in text


def test_coldstart_table_picks_best_one_colour_run():
    text = coldstart_table(_results())
    assert "| Image similarity | 0.0030 | 0.0100 |" in text
    assert "(weight 0.2) | 0.0200 | 0.0400 |" in text


def test_results_markdown_empty_results():
    text = results_markdown({})
    assert "to be filled in" in text
    assert "0.0" not in text


def test_results_markdown_lists_real_runs_only():
    text = results_markdown(_results(), {"blend": "results/plots/blend.png"})
    assert "`baselines.json`" in text and "31,788,324 transactions" in text and "2.0 min" in text
    assert "`candidates.json`" not in text
    assert "![blend](results/plots/blend.png)" in text
    feature_lines = [line for line in text.splitlines() if line.startswith("| `")]
    assert feature_lines[0].startswith("| `b`") and feature_lines[0].endswith("| + |")


def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n\n## Results\n\n{START_MARKER}\nold\n{END_MARKER}\n\n## Status\n")
    assert update_readme(readme, "new table")
    text = readme.read_text()
    assert "old" not in text and f"{START_MARKER}\nnew table\n{END_MARKER}" in text and text.endswith("## Status\n")
    assert not update_readme(readme, "new table")


def test_update_readme_requires_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# x\n")
    with pytest.raises(ValueError):
        update_readme(readme, "table")


def test_make_plots(tmp_path):
    pytest.importorskip("matplotlib")
    written = make_plots(_results(), tmp_path)
    assert set(written) == {"models", "blend", "candidates"}
    assert all(p.exists() and p.stat().st_size > 0 for p in written.values())
    assert make_plots({}, tmp_path / "empty") == {}


def test_make_report_script(tmp_path):
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    results.mkdir()
    for name, data in _results().items():
        (results / f"{name}.json").write_text(json.dumps(data))
    readme = tmp_path / "README.md"
    readme.write_text(f"{START_MARKER}\n{END_MARKER}\n")
    spec = importlib.util.spec_from_file_location("make_report", SCRIPTS / "make_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = ["--results-dir", str(results), "--readme", str(readme), "--plots-dir", str(results / "plots")]
    assert module.main(args) == 0
    text = readme.read_text()
    assert "![models](results/plots/models.png)" in text
    assert (results / "plots" / "blend.png").exists()


def test_comparison_table_only_with_data():
    assert comparison_table({"ranker": {"metrics": {}}}) is None
    assert "paired bootstrap" not in results_markdown({})
    results = {"ranker": {"ranker_vs": {"popularity_7d": {"diff": 0.01, "ci_low": 0.008, "ci_high": 0.012}}}}
    assert "| Popularity (last week) | +0.0100 | [+0.0080, +0.0120] |" in comparison_table(results)
    text = results_markdown(results)
    assert text.index("| Model |") < text.index("paired bootstrap") < text.index("Candidate recall")


def test_diversity_table_orders_caps_and_needs_data():
    assert diversity_table({"ranker": {"metrics": {"ranker": {"map@12": 0.03}}}}) is None

    def run(m, v):
        return {"metrics": {"map@12": m}, "diversity": {"product_variety": v, "type_variety": 0.5, "catalogue_coverage": 0.1}}

    ranker = run(0.03, 0.8)
    results = {
        "ranker": {
            "metrics": {"ranker": ranker["metrics"]},
            "diversity": {"ranker": ranker["diversity"]},
            "product_cap": {"1": run(0.028, 1.0), "2": run(0.029, 0.9)},
        }
    }
    lines = diversity_table(results).splitlines()
    assert lines[2].startswith("| Popularity (last week) | – |")
    assert lines[3] == "| Ranker | 0.0300 | 0.8000 | 0.5000 | 0.1000 |"
    assert lines[4].startswith("| Ranker, max 2 per product | 0.0290 | 0.9000")
    assert lines[5].startswith("| Ranker, max 1 per product | 0.0280 | 1.0000")
    assert "Variety of the top 12" in results_markdown(results)

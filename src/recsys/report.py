"""Results tables and plots for the README, built from the JSON files in ``results/``.

Each experiment script writes one summary JSON. This module reads whichever of
them exist, renders the README results section as Markdown (missing numbers
show as ``–``) and draws a few comparison plots. ``update_readme`` replaces the
text between the ``<!-- results:start -->`` / ``<!-- results:end -->`` markers,
so the rest of the README is left untouched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

Results = Mapping[str, Mapping[str, Any]]

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"
MISSING = "–"

CANDIDATE_SOURCES = ("repurchase", "cooc", "trending", "attr", "image", "sasrec")
BLEND_STEPS = (0, 1, 2, 3, 5, 10)


def load_results(results_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load every ``*.json`` in ``results_dir`` keyed by file stem; unreadable files are skipped."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            out[path.stem] = data
    return out


def dig(data: Any, *keys: Any) -> Any:
    """Nested lookup that returns ``None`` as soon as a key is missing."""
    for key in keys:
        if isinstance(data, Mapping) and key in data:
            data = data[key]
        elif isinstance(data, list) and isinstance(key, int) and -len(data) <= key < len(data):
            data = data[key]
        else:
            return None
    return data


def fmt(value: Any, digits: int = 4) -> str:
    """Format a table cell; ``None`` becomes the missing marker."""
    if value is None:
        return MISSING
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list[str], rows: list[list[Any]], digits: int = 4) -> str:
    """Markdown table; the first column is a label, the rest are formatted with ``fmt``."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row[0]] + [fmt(v, digits) for v in row[1:]]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def _metrics(m: Any) -> list[Any]:
    return [dig(m, "map@12"), dig(m, "recall@12"), dig(m, "ndcg@12")]


def _baseline(results: Results, name: str) -> Any:
    for run in dig(results, "baselines", "runs") or []:
        if run.get("name") == name:
            return run.get("metrics")
    return None


def main_rows(results: Results) -> list[list[Any]]:
    """``[label, map@12, recall@12, ndcg@12]`` for each model in the headline table."""
    return [
        ["Popularity (all history)", *_metrics(_baseline(results, "popularity_global"))],
        ["Popularity (last week)", *_metrics(_baseline(results, "popularity_7d"))],
        ["Repurchase + popularity", *_metrics(_baseline(results, "repurchase_popularity"))],
        ["Candidates in source order", *_metrics(dig(results, "ranker", "metrics", "candidate_order"))],
        ["Candidates + LightGBM ranker", *_metrics(dig(results, "ranker", "metrics", "ranker"))],
        ["+ Optuna-tuned parameters", *_metrics(dig(results, "ranker_tuned", "metrics", "ranker"))],
        ["+ SASRec candidates", *_metrics(dig(results, "ranker_sasrec", "metrics", "ranker"))],
        ["SASRec alone", *_metrics(dig(results, "sasrec", "standalone", "sasrec"))],
    ]


def main_table(results: Results) -> str:
    """Headline model comparison on the validation week."""
    return table(["Model", "MAP@12", "Recall@12", "NDCG@12"], main_rows(results))


def comparison_table(results: Results) -> str | None:
    """MAP@12 gain of the ranker over each reference with its bootstrap interval; ``None`` without data."""
    labels = {"popularity_7d": "Popularity (last week)", "candidate_order": "Candidates in source order"}
    rows: list[list[Any]] = []
    for name, c in (dig(results, "ranker", "ranker_vs") or {}).items():
        interval = f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]"
        rows.append([labels.get(name, name), f"{c['diff']:+.4f}", interval])
    return table(["Ranker vs", "MAP@12 difference", "95% CI"], rows) if rows else None


def diversity_table(results: Results) -> str | None:
    """MAP@12 next to list variety for each model and per-product cap; ``None`` without data."""
    ranker = dig(results, "ranker")
    runs = [
        ("Popularity (last week)", dig(ranker, "metrics", "popularity_7d"), dig(ranker, "diversity", "popularity_7d")),
        ("Ranker", dig(ranker, "metrics", "ranker"), dig(ranker, "diversity", "ranker")),
    ]
    for cap, run in sorted((dig(ranker, "product_cap") or {}).items(), key=lambda kv: int(kv[0]), reverse=True):
        runs.append((f"Ranker, max {cap} per product", dig(run, "metrics"), dig(run, "diversity")))
    if all(d is None for _, _, d in runs):
        return None
    columns = ("product_variety", "type_variety", "catalogue_coverage")
    rows = [[label, dig(m, "map@12"), *(dig(d, c) for c in columns)] for label, m, d in runs]
    return table(["Model", "MAP@12", "Product variety", "Type variety", "Catalogue coverage"], rows)


def _avg(value: Any) -> str:
    return MISSING if value is None else f"{value:.1f}"


def candidate_table(results: Results) -> str:
    """Per-source recall; SASRec and the unions come from ``sasrec.json``, the rest from ``candidates.json``."""
    base = dig(results, "candidates", "sources") or {}
    seq = dig(results, "sasrec", "candidates", "sources") or {}
    rows: list[list[Any]] = []
    for source in CANDIDATE_SOURCES:
        stats = base.get(source) or seq.get(source)
        rows.append([source, dig(stats, "recall"), _avg(dig(stats, "avg_candidates"))])
    union = dig(results, "sasrec", "candidates")
    without = dig(union, "union_without_sasrec") or {
        "recall": dig(results, "candidates", "union_recall"),
        "avg_candidates": dig(results, "candidates", "avg_candidates_per_user"),
    }
    rows.append(["union (without sasrec)", dig(without, "recall"), _avg(dig(without, "avg_candidates"))])
    with_seq = dig(union, "union_with_sasrec")
    rows.append(["union (with sasrec)", dig(with_seq, "recall"), _avg(dig(with_seq, "avg_candidates"))])
    return table(["Source", "Recall", "Avg candidates per user"], rows, digits=3)


def _best_image_run(runs: list[dict[str, Any]], max_per_product: int | None = None) -> dict[str, Any] | None:
    pool = [r for r in runs if r.get("name") == "image"]
    if max_per_product is not None:
        pool = [r for r in pool if r.get("max_per_product") == max_per_product]
    return max(pool, key=lambda r: r.get("map@12", 0.0), default=None)


def coldstart_table(results: Results) -> str:
    """Cold-start comparison: popularity, plain image similarity and the best tuned variant."""
    runs = dig(results, "coldstart", "runs") or []
    pop = next((r for r in runs if r.get("name") == "popularity_7d"), None)
    plain = next(
        (r for r in runs
         if r.get("name") == "image" and not r.get("popularity_weight") and not r.get("max_per_product")),
        None,
    )
    best = _best_image_run(runs, max_per_product=1)
    label = "+ popularity prior, one colour per product"
    if best is not None:
        label += f" (weight {best.get('popularity_weight')})"
    rows = [
        ["Popularity (last week)", dig(pop, "map@12"), dig(pop, "recall@12")],
        ["Image similarity", dig(plain, "map@12"), dig(plain, "recall@12")],
        [label, dig(best, "map@12"), dig(best, "recall@12")],
    ]
    return table(["Model", "MAP@12", "Recall@12"], rows)


def blend_table(results: Results, half_point: int = 3) -> str:
    """MAP@12 by history length for image only, history only and the blend."""
    runs = {r.get("n"): r for r in dig(results, "blend", "runs") or []}
    rows = []
    for n in BLEND_STEPS:
        run = runs.get(n)
        rows.append([
            str(n),
            dig(run, "image", "map@12"),
            dig(run, "history", "map@12"),
            dig(run, f"blend_h{half_point}", "map@12"),
        ])
    return table(["Purchases n", "Image only", "History only", f"Blend (half_point {half_point})"], rows)


def feature_table(results: Results, top: int = 10) -> str:
    """Top ranker features by mean absolute SHAP value."""
    features = dig(results, "feature_importance", "features") or []
    ranked = sorted(features, key=lambda f: f.get("mean_abs_shap", 0.0), reverse=True)[:top]
    rows = []
    for f in ranked:
        direction = f.get("direction")
        sign = MISSING if direction is None else ("+" if direction > 0 else "−")
        rows.append([f"`{f.get('feature')}`", f.get("mean_abs_shap"), f.get("gain"), sign])
    if not rows:
        rows = [[MISSING, None, None, MISSING]]
    return table(["Feature", "Mean abs SHAP", "Gain share", "Direction"], rows)


def run_info(results: Results) -> str:
    """One line per experiment with dataset size, run time and hardware."""
    lines = []
    for name, data in sorted(results.items()):
        hw = data.get("hardware") or {}
        seconds = data.get("total_seconds") or dig(data, "seconds", "total") or data.get("seconds")
        size = dig(data, "dataset_size", "transactions")
        parts = [f"`{name}.json`", str(data.get("dataset", MISSING))]
        if size is not None:
            parts.append(f"{size:,} transactions")
        if isinstance(seconds, (int, float)):
            parts.append(f"{seconds / 60:.1f} min")
        if hw:
            parts.append(f"{hw.get('cpu_count', '?')} CPUs, {hw.get('ram_gb', '?')} GB RAM")
        lines.append("- " + ", ".join(parts))
    return "\n".join(lines)


def results_markdown(results: Results, plots: Mapping[str, str] | None = None) -> str:
    """The README results section. ``plots`` maps plot name to a path relative to the README."""
    start = dig(results, "baselines", "valid_start") or "2020-09-16"
    end = dig(results, "baselines", "valid_end") or "2020-09-22"
    parts = [
        f"Validation week {start} to {end}, all customers with a purchase in that week.",
        main_table(results),
        "Candidate recall on the same week (50 per source):",
        candidate_table(results),
        "Cold start from one reference image (validation-week customers with 2+ purchases, history ignored):",
        coldstart_table(results),
        "Blend vs history length (MAP@12, same customers at every step):",
        blend_table(results),
        "Top ranker features by mean |SHAP| on the validation candidates (direction: sign of the correlation "
        "between feature value and SHAP value):",
        feature_table(results),
    ]
    diversity = diversity_table(results)
    if diversity:
        parts[2:2] = ["Variety of the top 12 (definitions under Usage, List variety):", diversity]
    comparison = comparison_table(results)
    if comparison:
        parts[2:2] = ["Ranker gain per customer, paired bootstrap over customers:", comparison]
    for name, path in (plots or {}).items():
        parts.append(f"![{name}]({path})")
    real = {k: v for k, v in results.items() if v.get("dataset") not in (None, "synthetic")}
    if real:
        parts.append("Runs:\n\n" + run_info(real))
    else:
        parts.append("Numbers to be filled in from `results/` once the full-data runs are done.")
    return "\n\n".join(parts)


def update_readme(readme: str | Path, section: str) -> bool:
    """Replace the marked results section in ``readme``. Returns True if the file changed."""
    path = Path(readme)
    text = path.read_text()
    pattern = re.compile(re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.S)
    if not pattern.search(text):
        raise ValueError(f"{path} has no {START_MARKER} ... {END_MARKER} block")
    new = pattern.sub(lambda _: f"{START_MARKER}\n{section.strip()}\n{END_MARKER}", text, count=1)
    if new == text:
        return False
    path.write_text(new)
    return True


def make_plots(results: Results, out_dir: str | Path) -> dict[str, Path]:
    """Draw the comparison plots that have data. Returns ``{name: path}`` for the files written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    rows = [(r[0], r[1]) for r in main_rows(results) if r[1] is not None]
    if rows:
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
        labels = [r[0] for r in rows][::-1]
        ax.barh(labels, [r[1] for r in rows][::-1], color="#4C72B0")
        ax.set_xlabel("MAP@12")
        ax.set_title("Validation week")
        fig.tight_layout()
        written["models"] = out / "models.png"
        fig.savefig(written["models"], dpi=120)
        plt.close(fig)

    runs = sorted(dig(results, "blend", "runs") or [], key=lambda r: r.get("n", 0))
    if runs:
        fig, ax = plt.subplots(figsize=(6, 4))
        ns = [r["n"] for r in runs]
        blends = [k for k in runs[0] if k.startswith("blend_h")]
        keys = ["image", "history"] + sorted(blends, key=lambda k: float(k[len("blend_h"):]))
        for key in keys:
            label = key.replace("blend_h", "blend, half_point ")
            ax.plot(ns, [dig(r, key, "map@12") or 0.0 for r in runs], marker="o", label=label)
        ax.set_xlabel("purchases in history")
        ax.set_ylabel("MAP@12")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        written["blend"] = out / "blend.png"
        fig.savefig(written["blend"], dpi=120)
        plt.close(fig)

    recall = {
        s: dig(results, "candidates", "sources", s, "recall") or dig(results, "sasrec", "candidates", "sources", s, "recall")
        for s in CANDIDATE_SOURCES
    }
    cand = [(s, r) for s, r in recall.items() if r is not None]
    if cand:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar([c[0] for c in cand], [c[1] for c in cand], color="#55A868")
        union = dig(results, "candidates", "union_recall")
        if union is not None:
            ax.axhline(union, color="black", linestyle="--", linewidth=1, label=f"union {union:.3f}")
            ax.legend()
        ax.set_ylabel("recall of candidates")
        fig.tight_layout()
        written["candidates"] = out / "candidates.png"
        fig.savefig(written["candidates"], dpi=120)
        plt.close(fig)

    return written

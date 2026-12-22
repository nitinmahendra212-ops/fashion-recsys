"""Print the results tables and rebuild plots from results/*.json.

    python scripts/make_report.py                       # print Markdown, update results/plots/
    python scripts/make_report.py --out results/summary.md

Experiments without a JSON yet show as "–".
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.report import load_results, make_plots, results_markdown  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", help="also write the Markdown to this file")
    p.add_argument("--plots-dir", default="results/plots")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    results = load_results(args.results_dir)
    plots = {} if args.no_plots else make_plots(results, args.plots_dir)
    shap_plot = Path(args.results_dir) / "feature_importance.png"   # written by train_ranker.py
    if shap_plot.exists():
        plots["feature importance"] = shap_plot
    base_dir = Path(args.out).resolve().parent if args.out else Path.cwd()
    rel = {name: Path(os.path.relpath(path.resolve(), base_dir)).as_posix() for name, path in plots.items()}
    section = results_markdown(results, rel)

    print(section)
    if args.out:
        Path(args.out).write_text(section + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

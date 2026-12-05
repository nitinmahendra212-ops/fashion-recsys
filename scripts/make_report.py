"""Rebuild the README results section and plots from results/*.json.

    python scripts/make_report.py              # updates README.md and results/plots/
    python scripts/make_report.py --print      # print the Markdown instead of writing it

Run it after committing new results; experiments without a JSON yet show as "–".
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.report import load_results, make_plots, results_markdown, update_readme  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--plots-dir", default="results/plots")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--print", dest="print_only", action="store_true")
    args = p.parse_args(argv)

    results = load_results(args.results_dir)
    plots = {} if args.no_plots else make_plots(results, args.plots_dir)
    shap_plot = Path(args.results_dir) / "feature_importance.png"   # written by train_ranker.py
    if shap_plot.exists():
        plots["feature importance"] = shap_plot
    readme_dir = Path(args.readme).resolve().parent
    rel = {name: Path(os.path.relpath(path.resolve(), readme_dir)).as_posix() for name, path in plots.items()}
    section = results_markdown(results, rel)

    if args.print_only:
        print(section)
        return 0
    changed = update_readme(args.readme, section)
    print(f"{len(results)} result files, {len(plots)} plots, README {'updated' if changed else 'unchanged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

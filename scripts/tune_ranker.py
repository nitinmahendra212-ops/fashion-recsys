"""Optuna search over the ranker's LightGBM parameters.

    python scripts/tune_ranker.py --trials 40       # full data in data/raw/
    python scripts/tune_ranker.py --sample          # synthetic data, quick check

Trains on weeks 2..N before validation and scores MAP@12 on the week right
before validation; the validation week is not touched. Writes
results/ranker_tuning.json, which train_ranker.py accepts via --params.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.baselines import top_items  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.ranking.features import build_week, stack_weeks  # noqa: E402
from recsys.ranking.tune import tune_ranker  # noqa: E402
from recsys.synthetic import make_sample_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ranker import make_sources  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--train-weeks", type=int, default=3, help="training weeks after the holdout week")
    p.add_argument("--per-source", type=int, default=30)
    p.add_argument("--history-days", type=int, default=180)
    p.add_argument("--max-users", type=int, default=50_000, help="customers sampled per week (keeps trials fast)")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--timeout", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--out", default="results/ranker_tuning.json")
    p.add_argument("--sample", action="store_true")
    args = p.parse_args(argv)

    start = time.perf_counter()
    ds = make_sample_dataset(n_users=800, n_items=300, n_days=70) if args.sample else load_dataset(args.raw_dir, args.cache_dir)
    sources = make_sources(ds, args.sample, args.embeddings)

    def week(shift: int):
        return build_week(
            ds.transactions, ds.articles, ds.customers, sources,
            shift_weeks=shift, per_source=args.per_source, history_days=args.history_days, max_users=args.max_users,
        )

    holdout = week(1)
    train = stack_weeks([week(s) for s in range(2, args.train_weeks + 2)])
    build_s = time.perf_counter() - start
    print(f"built {len(train)} training rows and {len(holdout.frame)} holdout rows in {build_s:.0f}s", flush=True)

    history = ds.transactions[ds.transactions["t_dat"] < holdout.week_start]
    base = {"min_data_in_leaf": 5} if args.sample else None
    result = tune_ranker(
        train, holdout.frame, holdout.truth, top_items(history, n=12, days=7),
        n_trials=args.trials, num_boost_round=args.rounds, base_params=base, timeout=args.timeout,
    )
    print(f"best holdout map@12 {result.best_value:.5f} at {result.best_iteration} rounds: {result.best_params}")

    payload = {
        "experiment": "ranker_tuning",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "holdout_week": [str(holdout.week_start.date()), str(holdout.week_end.date())],
        "config": vars(args),
        "best_params": result.best_params,
        "best_value": round(result.best_value, 5),
        "best_iteration": result.best_iteration,
        "trials": result.trials,
        "seconds": {"build": round(build_s, 1), "total": round(time.perf_counter() - start, 1)},
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

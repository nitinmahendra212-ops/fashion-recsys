"""Evaluate the baselines on the last week of the H&M data.

    python scripts/run_baselines.py                       # full data in data/raw/
    python scripts/run_baselines.py --sample              # synthetic data, quick check

Writes results/baselines.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.baselines import PopularityRecommender, RepurchaseRecommender  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.evaluate import evaluate_recommenders, format_table, hardware_info, write_json  # noqa: E402
from recsys.segments import activity_segments, evaluate_by_segment, format_segment_table  # noqa: E402
from recsys.split import time_split  # noqa: E402
from recsys.synthetic import make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--train-days", type=int, default=None, help="limit training history (default: all)")
    p.add_argument("--out", default="results/baselines.json")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    ds = make_sample_dataset() if args.sample else load_dataset(args.raw_dir, args.cache_dir)
    load_s = time.perf_counter() - start

    split = time_split(ds.transactions, train_days=args.train_days)
    recommenders = [
        PopularityRecommender(days=None),
        PopularityRecommender(days=7),
        RepurchaseRecommender(),
    ]
    report = evaluate_recommenders(split, recommenders)
    print(format_table(report))

    truth = split.ground_truth()
    segments = activity_segments(split.train, list(truth))
    by_segment = {
        rec.name: evaluate_by_segment(truth, rec.recommend(list(truth), k=report.k), segments, report.k)
        for rec in recommenders
    }
    print()
    print(f"MAP@{report.k} by training purchases (users per bucket):")
    print(format_segment_table(by_segment, report.k))

    payload = {
        "experiment": "baselines",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "dataset_size": {
            "transactions": len(ds.transactions),
            "articles": len(ds.articles),
            "customers": len(ds.customers),
        },
        "config": {"train_days": args.train_days, "val_days": 7, "k": report.k},
        **report.to_dict(),
        "by_segment": by_segment,
        "load_seconds": round(load_s, 1),
        "total_seconds": round(time.perf_counter() - start, 1),
        "hardware": hardware_info(),
    }
    out = write_json(payload, args.out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Precompute recommendations and cold-start files for the API.

    python scripts/build_serving.py                    # needs models/ranker.txt from train_ranker.py
    python scripts/build_serving.py --sample           # synthetic data, trains a small ranker inline

Scores every customer active in the last --active-days with the saved ranker,
using all transactions as history (i.e. recommendations for the week after the
dataset ends), and writes the artifact directory read by recsys.api. The ranker
must have been trained with the same candidate sources (train_ranker.py without
--sasrec).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recsys.data import load_dataset  # noqa: E402
from recsys.embeddings import ArticleEmbeddings  # noqa: E402
from recsys.pipeline import classic_sources  # noqa: E402
from recsys.ranking.features import build_week, stack_weeks  # noqa: E402
from recsys.ranking.ranker import LambdaRanker  # noqa: E402
from recsys.serving import save_artifacts, score_customers  # noqa: E402
from recsys.synthetic import make_image_embeddings, make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--model", default="models/ranker.txt")
    p.add_argument("--active-days", type=int, default=90, help="customers with a purchase in this window get a list")
    p.add_argument("--history-days", type=int, default=180)
    p.add_argument("--per-source", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=50_000)
    p.add_argument("--half-point", type=float, default=3.0)
    p.add_argument("--out", default="models/serving")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    if args.sample:
        ds = make_sample_dataset(n_users=800, n_items=300, n_days=70)
        emb: ArticleEmbeddings | None = make_image_embeddings(ds.articles)
        sources = classic_sources(ds, sample=True)
        weeks = [build_week(ds.transactions, ds.articles, ds.customers, sources, shift_weeks=w, per_source=args.per_source) for w in (1, 2)]
        ranker = LambdaRanker(num_boost_round=50, early_stopping_rounds=None)
        ranker.params.update(min_data_in_leaf=5, num_leaves=15)
        ranker.fit(stack_weeks(weeks))
    else:
        if not Path(args.model).exists():
            print(f"no ranker at {args.model}; run scripts/train_ranker.py first")
            return 1
        ds = load_dataset(args.raw_dir, args.cache_dir)
        emb = ArticleEmbeddings.load(args.embeddings) if Path(args.embeddings).exists() else None
        sources = classic_sources(ds, embeddings_path=args.embeddings)
        ranker = LambdaRanker.load(args.model)

    tx = ds.transactions
    last = tx["t_dat"].max().normalize()
    history = tx[tx["t_dat"] >= last - pd.Timedelta(days=args.history_days - 1)]
    active = history.loc[history["t_dat"] >= last - pd.Timedelta(days=args.active_days - 1), "customer_id"].unique()
    print(f"scoring {len(active)} customers", flush=True)
    recs = score_customers(
        history, ds.articles, ds.customers, sources, ranker, sorted(active.tolist()),
        per_source=args.per_source, batch_size=args.batch_size,
    )
    out = save_artifacts(
        args.out, recs, history, ds.articles, emb, half_point=args.half_point,
        extra_meta={"active_days": args.active_days, "seconds": round(time.perf_counter() - start, 1)},
    )
    print(f"wrote {out} ({len(recs)} customers, {time.perf_counter() - start:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

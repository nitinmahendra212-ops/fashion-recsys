"""Train SASRec on purchase sequences and compare it with the classic candidate sources.

    python scripts/train_sasrec.py                       # full data in data/raw/
    python scripts/train_sasrec.py --device cuda         # or mps on Apple silicon
    python scripts/train_sasrec.py --sample              # synthetic data, quick check

Reports, on the validation week:
- SASRec as a standalone recommender (top 12, popular items fill customers it
  has no sequence for) next to last-week popularity
- candidate recall of the classic sources, of SASRec, and of the union with and
  without SASRec, which is what matters for the ranker

Writes results/sasrec.json and the model to models/sasrec.pt.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.baselines import top_items  # noqa: E402
from recsys.candidates.merge import candidate_recall_report, format_report, merge_candidates  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.metrics import evaluate  # noqa: E402
from recsys.pipeline import classic_sources  # noqa: E402
from recsys.ranking.ranker import fill_with_popular  # noqa: E402
from recsys.sequential import SASRecCandidates, SASRecConfig  # noqa: E402
from recsys.split import time_split  # noqa: E402
from recsys.synthetic import make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    defaults = SASRecConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--train-days", type=int, default=180, help="history window used to train SASRec")
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--dim", type=int, default=defaults.dim)
    p.add_argument("--layers", type=int, default=defaults.layers)
    p.add_argument("--max-len", type=int, default=defaults.max_len)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--negatives", type=int, default=defaults.negatives)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--device", default="auto", help="cpu, cuda, mps or auto")
    p.add_argument("--per-source", type=int, default=50)
    p.add_argument("--out", default="results/sasrec.json")
    p.add_argument("--model-out", default="models/sasrec.pt")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    ds = make_sample_dataset(n_users=800, n_items=300, n_days=70) if args.sample else load_dataset(args.raw_dir, args.cache_dir)
    split = time_split(ds.transactions)
    truth = split.ground_truth()
    users = list(truth)
    print(f"loaded in {time.perf_counter() - start:.0f}s, {len(users)} validation customers", flush=True)

    config = SASRecConfig(
        max_len=args.max_len, dim=args.dim, layers=args.layers, epochs=args.epochs,
        batch_size=args.batch_size, negatives=args.negatives, lr=args.lr,
        min_item_count=1 if args.sample else defaults.min_item_count,
    )
    sasrec = SASRecCandidates(config=config, train_days=args.train_days, device=args.device, log_every=0 if args.sample else 500)
    sasrec.fit(split.train)
    sasrec.save(args.model_out)
    print(f"trained in {sasrec.train_seconds:.0f}s, loss per epoch {[round(x, 3) for x in sasrec.loss_history]}", flush=True)

    popular = top_items(split.train, n=12, days=7)
    t0 = time.perf_counter()
    sasrec_recs = sasrec.recommend(users, k=12)
    predict_seconds = time.perf_counter() - t0
    standalone = {
        "sasrec": evaluate(truth, fill_with_popular(sasrec_recs, users, popular)),
        "popularity_7d": evaluate(truth, fill_with_popular({}, users, popular)),
    }
    for name, m in standalone.items():
        print(f"{name:14s} map@12 {m['map@12']:.4f}  recall@12 {m['recall@12']:.4f}  ndcg@12 {m['ndcg@12']:.4f}")

    classic = []
    for src in classic_sources(ds, args.sample, args.embeddings):
        src.fit(split.train)
        classic.append(src.generate(users, n=args.per_source))
    seq = sasrec.generate(users, n=args.per_source)
    without = candidate_recall_report(merge_candidates(classic), truth)
    with_sasrec = candidate_recall_report(merge_candidates([*classic, seq]), truth)
    print(format_report(with_sasrec))
    print(f"union recall without sasrec {without['union_recall']:.4f}, with {with_sasrec['union_recall']:.4f}")

    payload = {
        "experiment": "sasrec",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "dataset_size": {"transactions": len(ds.transactions), "articles": len(ds.articles)},
        "valid_start": str(split.valid_start.date()),
        "valid_end": str(split.valid_end.date()),
        "valid_users": len(users),
        "users_with_sequence": len(sasrec_recs),
        "model": sasrec.summary(),
        "device": args.device,
        "standalone": {k: {m: round(v, 5) for m, v in r.items()} for k, r in standalone.items()},
        "candidates": {
            "per_source": args.per_source,
            "sources": with_sasrec["sources"],
            "union_without_sasrec": {"recall": without["union_recall"], "recall_at": without["union_recall_at"],
                                     "avg_candidates": without["avg_candidates_per_user"]},
            "union_with_sasrec": {"recall": with_sasrec["union_recall"], "recall_at": with_sasrec["union_recall_at"],
                                  "avg_candidates": with_sasrec["avg_candidates_per_user"]},
        },
        "seconds": {"train": round(sasrec.train_seconds, 1), "predict_top12": round(predict_seconds, 1),
                    "total": round(time.perf_counter() - start, 1)},
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

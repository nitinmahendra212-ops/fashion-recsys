"""Evaluate the cold-start blend as a customer accumulates purchases.

    python scripts/eval_blend.py              # needs data/processed/clip_embeddings.npz
    python scripts/eval_blend.py --sample     # synthetic data and embeddings

Same reference-photo proxy as eval_coldstart.py (first validation-week article
is the photo, the rest are targets), restricted to customers with at least
max(--steps) distinct purchases before the validation week. For each step n,
their training history is cut to the n most recent articles, the classic
candidate sources are refit, and three lists are compared on the same
customers:

- image: cold-start recommendations from the reference photo only
- history: candidates from the truncated history, ordered by rank fusion
- blend: both, with the history weight n / (n + half_point)

Writes results/blend.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.blend import (  # noqa: E402
    blend_recommendations,
    fused_candidate_order,
    history_weight,
    interaction_counts,
    truncate_history,
)
from recsys.coldstart import ImageColdStart, recommend_from_references, reference_item_queries  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.embeddings import ArticleEmbeddings  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.metrics import evaluate  # noqa: E402
from recsys.pipeline import classic_sources  # noqa: E402
from recsys.ranking.features import generate_candidates  # noqa: E402
from recsys.split import time_split  # noqa: E402
from recsys.synthetic import make_image_embeddings, make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--steps", default="0,1,2,3,5,10", help="history lengths to simulate")
    p.add_argument("--half-points", default="1,3,10", help="values of half_point to compare")
    p.add_argument("--history-days", type=int, default=90, help="training window for the candidate sources")
    p.add_argument("--per-source", type=int, default=30)
    p.add_argument("--max-users", type=int, default=20_000, help="sample of query customers")
    p.add_argument("--out", default="results/blend.json")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    steps = sorted({int(s) for s in args.steps.split(",")})
    half_points = [float(h) for h in args.half_points.split(",")]
    if args.sample:
        ds = make_sample_dataset(n_users=800, n_items=300, n_days=70)
        emb = make_image_embeddings(ds.articles)
    else:
        if not Path(args.embeddings).exists():
            print(f"no embeddings at {args.embeddings}; run notebooks/image_embeddings.ipynb first")
            return 1
        ds = load_dataset(args.raw_dir, args.cache_dir)
        emb = ArticleEmbeddings.load(args.embeddings)

    split = time_split(ds.transactions, train_days=args.history_days)
    queries, truth = reference_item_queries(split.valid, emb)
    counts = interaction_counts(split.train)
    eligible = sorted(c for c in queries if counts.get(c, 0) >= max(steps))
    if len(eligible) > args.max_users:
        eligible = eligible[:: max(1, len(eligible) // args.max_users)][: args.max_users]
    queries = {c: queries[c] for c in eligible}
    truth = {c: truth[c] for c in eligible}
    print(f"{len(queries)} query customers with at least {max(steps)} purchases", flush=True)
    if not queries:
        print("no eligible customers; lower --steps")
        return 1

    cold = ImageColdStart(emb, ds.articles).fit(split.train)
    image_recs = recommend_from_references(cold, queries, k=50)
    image_metrics = evaluate(truth, {c: v[:12] for c, v in image_recs.items()})

    runs = []
    for n in steps:
        t0 = time.perf_counter()
        train_n = truncate_history(split.train, eligible, n)
        merged = generate_candidates(classic_sources(ds, args.sample, args.embeddings), train_n, eligible, args.per_source)
        history_recs = fused_candidate_order(merged, k=50)
        row = {
            "n": n,
            "image": image_metrics,
            "history": evaluate(truth, {c: history_recs.get(c, [])[:12] for c in eligible}),
        }
        for h in half_points:
            blended = blend_recommendations(image_recs, history_recs, {c: n for c in eligible}, k=12, half_point=h)
            row[f"blend_h{h:g}"] = {"history_weight": round(history_weight(n, h), 3), **evaluate(truth, blended)}
        row["seconds"] = round(time.perf_counter() - t0, 1)
        runs.append(row)
        summary = "  ".join(f"{k} {v['map@12']:.4f}" for k, v in row.items() if isinstance(v, dict))
        print(f"n={n:<3} map@12  {summary}", flush=True)

    def rounded(value: object) -> object:
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        return round(value, 5) if isinstance(value, float) else value

    payload = {
        "experiment": "coldstart_blend",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "valid_start": str(split.valid_start.date()),
        "valid_end": str(split.valid_end.date()),
        "query_customers": len(queries),
        "config": {
            "steps": steps,
            "half_points": half_points,
            "history_days": args.history_days,
            "per_source": args.per_source,
        },
        "runs": [rounded(r) for r in runs],
        "seconds": round(time.perf_counter() - start, 1),
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

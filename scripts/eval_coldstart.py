"""Evaluate cold-start recommendations from a single reference image.

    python scripts/eval_coldstart.py                 # needs data/processed/clip_embeddings.npz
    python scripts/eval_coldstart.py --sample        # synthetic data and embeddings

Proxy task on the validation week: for each customer with at least two distinct
purchases, the first article bought plays the reference photo (its CLIP image
embedding is the query) and the remaining articles are the targets. History is
ignored, as for a brand-new user. Compares a grid of popularity weights and
colour-variant limits with last-week popularity on the same customers.

Writes results/coldstart.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.baselines import top_items  # noqa: E402
from recsys.coldstart import ImageColdStart, recommend_from_references, reference_item_queries  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.embeddings import ArticleEmbeddings  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.metrics import evaluate  # noqa: E402
from recsys.split import time_split  # noqa: E402
from recsys.synthetic import make_image_embeddings, make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--weights", default="0,0.05,0.1,0.2,0.5", help="popularity weights to try")
    p.add_argument("--max-users", type=int, default=50_000, help="sample of query customers")
    p.add_argument("--out", default="results/coldstart.json")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    if args.sample:
        ds = make_sample_dataset(n_users=800, n_items=300, n_days=70)
        emb = make_image_embeddings(ds.articles)
    else:
        if not Path(args.embeddings).exists():
            print(f"no embeddings at {args.embeddings}; run notebooks/image_embeddings.ipynb first")
            return 1
        ds = load_dataset(args.raw_dir, args.cache_dir)
        emb = ArticleEmbeddings.load(args.embeddings)
    split = time_split(ds.transactions)
    queries, truth = reference_item_queries(split.valid, emb)
    if len(queries) > args.max_users:
        keep = sorted(queries)[:: max(1, len(queries) // args.max_users)][: args.max_users]
        queries = {c: queries[c] for c in keep}
        truth = {c: truth[c] for c in keep}
    print(f"{len(queries)} query customers", flush=True)

    popular = top_items(split.train, n=12, days=7)
    runs = [{"name": "popularity_7d", **evaluate(truth, {c: popular for c in queries})}]
    for max_per_product in (0, 1):
        for weight in (float(w) for w in args.weights.split(",")):
            t0 = time.perf_counter()
            model = ImageColdStart(emb, ds.articles, popularity_weight=weight, max_per_product=max_per_product)
            model.fit(split.train)
            metrics = evaluate(truth, recommend_from_references(model, queries))
            runs.append(
                {
                    "name": "image",
                    "popularity_weight": weight,
                    "max_per_product": max_per_product,
                    **metrics,
                    "seconds": round(time.perf_counter() - t0, 1),
                }
            )
            print(f"weight {weight:<5} max/product {max_per_product}  map@12 {metrics['map@12']:.4f}  recall@12 {metrics['recall@12']:.4f}", flush=True)

    best = max((r for r in runs if r["name"] == "image"), key=lambda r: r["map@12"])
    payload = {
        "experiment": "coldstart",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "valid_start": str(split.valid_start.date()),
        "valid_end": str(split.valid_end.date()),
        "query_customers": len(queries),
        "embedding_dim": emb.dim,
        "runs": [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in runs],
        "best": {k: best[k] for k in ("popularity_weight", "max_per_product", "map@12", "recall@12")},
        "seconds": round(time.perf_counter() - start, 1),
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

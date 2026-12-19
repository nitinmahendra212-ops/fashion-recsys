"""Train the LambdaRank ranker on earlier weeks and evaluate it on the validation week.

    python scripts/train_ranker.py                  # full data in data/raw/
    python scripts/train_ranker.py --sample         # synthetic data, quick check
    python scripts/train_ranker.py --params results/ranker_tuning.json
    python scripts/train_ranker.py --sasrec          # add SASRec as a candidate source

Training weeks are the ``--train-weeks`` weeks before the validation week; each
uses only transactions before it for candidates and features. The training
week closest to validation is held out as the early-stopping set.

With ``--sasrec`` the sequential model is trained once, on the history before
the earliest training week (weeks are built oldest first), and only its input
sequences are refreshed for later weeks. Retraining per week would cost one
full training run per week and is not needed to avoid leakage.

Writes results/ranker.json (metrics vs the candidate order and the best
baseline, list variety, effect of a per-product cap, config, timings,
hardware) and the model to models/ranker.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.baselines import Recommendations, top_items  # noqa: E402
from recsys.candidates import recent_window  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.diversity import article_attribute, cap_per_product, list_diversity  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.metrics import evaluate  # noqa: E402
from recsys.pipeline import classic_sources  # noqa: E402
from recsys.ranking.explain import feature_importance, plot_importance, shap_importance  # noqa: E402
from recsys.ranking.features import WeekFrame, build_week, stack_weeks  # noqa: E402
from recsys.ranking.ranker import LambdaRanker, candidate_order_scores, fill_with_popular, top_k  # noqa: E402
from recsys.sequential import SASRecCandidates, SASRecConfig  # noqa: E402
from recsys.significance import compare_to_references  # noqa: E402
from recsys.synthetic import make_sample_dataset  # noqa: E402

CAP_DEPTH = 60
PRODUCT_CAPS = (1, 2)


def load_params(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text())
    return dict(payload.get("best_params", payload))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--train-weeks", type=int, default=3)
    p.add_argument("--per-source", type=int, default=30)
    p.add_argument("--history-days", type=int, default=180, help="history window for candidates and features")
    p.add_argument("--max-train-users", type=int, default=150_000, help="customers sampled per training week")
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--params", default=None, help="JSON with LightGBM params (e.g. tuning output)")
    p.add_argument("--sasrec", action="store_true", help="add SASRec as a candidate source")
    p.add_argument("--sasrec-epochs", type=int, default=SASRecConfig().epochs)
    p.add_argument("--device", default="auto", help="device for SASRec: cpu, cuda, mps or auto")
    p.add_argument("--out", default="results/ranker.json")
    p.add_argument("--importance-out", default="results/feature_importance.json")
    p.add_argument("--model-out", default="models/ranker.txt")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    ds = make_sample_dataset(n_users=800, n_items=300, n_days=70) if args.sample else load_dataset(args.raw_dir, args.cache_dir)
    sources = classic_sources(ds, args.sample, args.embeddings)
    if args.sasrec:
        sources.append(
            SASRecCandidates(
                config=SASRecConfig(epochs=args.sasrec_epochs, min_item_count=1 if args.sample else 2),
                train_days=args.history_days, refit=False, device=args.device,
            )
        )
    timings: dict[str, float] = {"load": round(time.perf_counter() - start, 1)}

    def week(shift: int, max_users: int | None) -> WeekFrame:
        t0 = time.perf_counter()
        w = build_week(
            ds.transactions, ds.articles, ds.customers, sources,
            shift_weeks=shift, per_source=args.per_source, history_days=args.history_days, max_users=max_users,
        )
        timings[f"week_{shift}"] = round(time.perf_counter() - t0, 1)
        print(f"week -{shift}: {len(w.frame)} rows, {w.frame['label'].mean():.4f} positive, {timings[f'week_{shift}']}s", flush=True)
        return w

    # oldest week first, so a source that trains only once never sees a later week
    train_weeks = [week(s, args.max_train_users) for s in range(args.train_weeks, 0, -1)][::-1]
    valid = week(0, None)
    stop_week, fit_weeks = train_weeks[0], train_weeks[1:] or train_weeks

    model = LambdaRanker(num_boost_round=args.rounds)
    model.params.update(load_params(args.params))
    if args.sample:
        model.params.update(min_data_in_leaf=5, num_leaves=15)
    t0 = time.perf_counter()
    model.fit(stack_weeks(fit_weeks), stop_week.frame if len(train_weeks) > 1 else None)
    timings["train"] = round(time.perf_counter() - t0, 1)
    model.save(args.model_out)

    history = ds.transactions[ds.transactions["t_dat"] < valid.week_start]
    popular = top_items(history, n=12, days=7)
    truth = valid.truth
    users = list(truth)
    # deep lists, so the per-product cap below has something to promote
    deep = top_k(valid.frame, model.predict(valid.frame), k=CAP_DEPTH)
    recs = {
        "ranker": fill_with_popular(deep, users, popular),
        "candidate_order": fill_with_popular(top_k(valid.frame, candidate_order_scores(valid.frame)), users, popular),
        "popularity_7d": fill_with_popular({}, users, popular),
    }
    results = {name: evaluate(truth, r) for name, r in recs.items()}
    for name, m in results.items():
        print(f"{name:16s} map@12 {m['map@12']:.4f}  recall@12 {m['recall@12']:.4f}  ndcg@12 {m['ndcg@12']:.4f}")

    comparisons = compare_to_references(truth, recs["ranker"], {n: r for n, r in recs.items() if n != "ranker"})
    for name, c in comparisons.items():
        print(f"ranker vs {name}: map@12 {c['diff']:+.4f}  95% CI [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]")

    product_of = article_attribute(ds.articles, "product_code")
    type_of = article_attribute(ds.articles, "product_type_name")
    on_sale = recent_window(history, days=28)[0]["article_id"].unique().tolist()

    def diversity(r: Recommendations) -> dict[str, float]:
        return {m: round(v, 5) for m, v in list_diversity(r, product_of, type_of, on_sale).items()}

    caps: dict[str, Any] = {}
    for cap in PRODUCT_CAPS:
        capped = fill_with_popular(cap_per_product(deep, product_of, cap), users, popular)
        caps[str(cap)] = {
            "metrics": {m: round(v, 5) for m, v in evaluate(truth, capped).items()},
            "diversity": diversity(capped),
            "vs_ranker": compare_to_references(truth, capped, {"ranker": recs["ranker"]})["ranker"],
        }
        c = caps[str(cap)]
        print(f"max {cap} per product: map@12 {c['vs_ranker']['diff']:+.4f} vs ranker, "
              f"product variety {c['diversity']['product_variety']:.3f}")

    importance = feature_importance(model.booster).merge(
        shap_importance(model.booster, valid.frame.reindex(columns=model.features), max_rows=50_000), on="feature"
    )
    write_json({"experiment": "feature_importance", "features": importance.to_dict(orient="records")}, args.importance_out)
    try:
        plot_importance(importance, Path(args.importance_out).with_suffix(".png"))
    except ImportError:
        print("matplotlib not installed, skipping the importance plot")
    print(importance.head(15).to_string(index=False))

    payload = {
        "experiment": "ranker",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "dataset_size": {"transactions": len(ds.transactions), "articles": len(ds.articles), "customers": len(ds.customers)},
        "valid_start": str(valid.week_start.date()),
        "valid_end": str(valid.week_end.date()),
        "valid_users": len(users),
        "train_rows": int(sum(len(w.frame) for w in fit_weeks)),
        "valid_rows": int(len(valid.frame)),
        "config": {
            "train_weeks": args.train_weeks,
            "per_source": args.per_source,
            "history_days": args.history_days,
            "max_train_users": args.max_train_users,
            "sources": [s.name for s in sources],
            "params": model.params,
            "best_iteration": model.best_iteration,
            "n_features": len(model.features),
        },
        "metrics": {k: {m: round(v, 5) for m, v in r.items()} for k, r in results.items()},
        "ranker_vs": comparisons,
        "diversity": {name: diversity(r) for name, r in recs.items()},
        "product_cap": caps,
        "seconds": {**timings, "total": round(time.perf_counter() - start, 1)},
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

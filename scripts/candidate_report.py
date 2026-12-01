"""Measure recall of each candidate source and of the merged set on the validation week.

    python scripts/candidate_report.py                    # full data in data/raw/
    python scripts/candidate_report.py --sample           # synthetic data, quick check

The image source is included when data/processed/clip_embeddings.npz exists
(see notebooks/image_embeddings.ipynb). Writes results/candidates.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.candidates.attributes import AttributeSimilarityCandidates  # noqa: E402
from recsys.candidates.cooccurrence import CooccurrenceCandidates  # noqa: E402
from recsys.candidates.image import ImageEmbeddingCandidates  # noqa: E402
from recsys.candidates.merge import candidate_recall_report, format_report, merge_candidates  # noqa: E402
from recsys.candidates.repurchase import RepurchaseCandidates  # noqa: E402
from recsys.candidates.trending import SegmentTrendingCandidates  # noqa: E402
from recsys.data import load_dataset  # noqa: E402
from recsys.embeddings import ArticleEmbeddings  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402
from recsys.split import time_split  # noqa: E402
from recsys.synthetic import make_image_embeddings, make_sample_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--cache-dir", default="data/processed")
    p.add_argument("--embeddings", default="data/processed/clip_embeddings.npz")
    p.add_argument("--per-source", type=int, default=50, help="candidates per user from each source")
    p.add_argument("--out", default="results/candidates.json")
    p.add_argument("--sample", action="store_true", help="use the synthetic dataset instead of data/raw")
    args = p.parse_args(argv)

    start = time.perf_counter()
    ds = make_sample_dataset() if args.sample else load_dataset(args.raw_dir, args.cache_dir)
    split = time_split(ds.transactions)
    truth = split.ground_truth()
    users = list(truth)
    print(f"loaded in {time.perf_counter() - start:.0f}s, {len(users)} validation customers")

    sources: list[Any] = [
        RepurchaseCandidates(),
        CooccurrenceCandidates(),
        SegmentTrendingCandidates(ds.customers),
        AttributeSimilarityCandidates(ds.articles),
    ]
    if args.sample:
        sources.append(ImageEmbeddingCandidates(make_image_embeddings(ds.articles)))
    elif Path(args.embeddings).exists():
        sources.append(ImageEmbeddingCandidates(ArticleEmbeddings.load(args.embeddings)))
    else:
        print(f"no embeddings at {args.embeddings}, skipping the image source")

    frames, timings = [], {}
    for src in sources:
        t0 = time.perf_counter()
        src.fit(split.train)
        frames.append(src.generate(users, n=args.per_source))
        timings[src.name] = round(time.perf_counter() - t0, 1)
        print(f"{src.name}: {len(frames[-1])} rows in {timings[src.name]}s", flush=True)

    merged = merge_candidates(frames)
    report = candidate_recall_report(merged, truth)
    print(format_report(report))

    payload = {
        "experiment": "candidates",
        "dataset": "synthetic" if args.sample else "hm-personalized-fashion",
        "dataset_size": {"transactions": len(ds.transactions), "articles": len(ds.articles)},
        "valid_start": str(split.valid_start.date()),
        "valid_end": str(split.valid_end.date()),
        "config": {"per_source": args.per_source, "sources": [s.name for s in sources]},
        **report,
        "source_seconds": timings,
        "total_seconds": round(time.perf_counter() - start, 1),
        "hardware": hardware_info(),
    }
    print(f"wrote {write_json(payload, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

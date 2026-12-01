"""Compute CLIP image embeddings for every article that has an image.

    python scripts/embed_images.py                          # data/raw/images -> data/processed/clip_embeddings.npz
    python scripts/embed_images.py --limit 2000             # quick check on a subset

Needs the extra packages in requirements-vision.txt. Runs on CPU (about an hour
for the full catalogue with ViT-B/32) or much faster on a GPU, see
notebooks/image_embeddings.ipynb.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.embeddings import DEFAULT_CLIP_MODEL, clip_image_encoder, embed_articles  # noqa: E402
from recsys.evaluate import hardware_info, write_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--articles", default="data/raw/articles.csv")
    p.add_argument("--images-dir", default="data/raw/images")
    p.add_argument("--out", default="data/processed/clip_embeddings.npz")
    p.add_argument("--summary", default="results/image_embeddings.json")
    p.add_argument("--model", default=DEFAULT_CLIP_MODEL)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    ids = pd.read_csv(args.articles, usecols=["article_id"])["article_id"].astype(int).tolist()
    if args.limit:
        ids = ids[: args.limit]

    start = time.perf_counter()
    encode = clip_image_encoder(args.model, args.device)

    def progress(done: int, total: int) -> None:
        if done % (args.batch_size * 50) < args.batch_size or done == total:
            print(f"{done}/{total} images, {time.perf_counter() - start:.0f}s", flush=True)

    emb = embed_articles(ids, args.images_dir, encode, args.batch_size, progress)
    out = emb.save(args.out)
    seconds = time.perf_counter() - start
    print(f"wrote {out}: {len(emb)} vectors, dim {emb.dim}")

    write_json(
        {
            "experiment": "image_embeddings",
            "model": args.model,
            "articles": len(ids),
            "embedded": len(emb),
            "dim": emb.dim,
            "seconds": round(seconds, 1),
            "images_per_second": round(len(emb) / max(seconds, 1e-9), 1),
            "hardware": hardware_info(),
        },
        args.summary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

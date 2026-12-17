"""Article image embeddings.

Embeddings are computed once (``scripts/embed_images.py``, CPU or GPU) and
stored as an ``.npz`` with ``article_ids`` and L2-normalised ``vectors`` in
float16, about 110 MB for the full catalogue with a 512-d CLIP model.

The CLIP encoder is only imported when used, so the rest of the package does
not need torch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"

ImageEncoder = Callable[[Sequence[Path]], np.ndarray]


def image_path(images_dir: Path | str, article_id: int) -> Path:
    """Kaggle layout: ``images/010/0108775015.jpg`` (first three digits of the padded id)."""
    padded = f"{int(article_id):010d}"
    return Path(images_dir) / padded[:3] / f"{padded}.jpg"


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation, safe for zero vectors."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


@dataclass
class ArticleEmbeddings:
    """Article ids and their L2-normalised embedding vectors, aligned by row."""

    article_ids: np.ndarray
    vectors: np.ndarray

    def __post_init__(self) -> None:
        self.article_ids = np.asarray(self.article_ids, dtype=np.int64)
        self.vectors = l2_normalize(self.vectors)
        if len(self.article_ids) != len(self.vectors):
            raise ValueError("article_ids and vectors have different lengths")

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.article_ids)

    def subset(self, article_ids: Iterable[int]) -> ArticleEmbeddings:
        wanted = np.asarray(list(article_ids), dtype=np.int64)
        mask = np.isin(self.article_ids, wanted)
        return ArticleEmbeddings(self.article_ids[mask], self.vectors[mask])

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, article_ids=self.article_ids, vectors=self.vectors.astype(np.float16))
        return out

    @classmethod
    def load(cls, path: Path | str) -> ArticleEmbeddings:
        with np.load(path) as data:
            return cls(data["article_ids"], data["vectors"].astype(np.float32))


def embed_articles(
    article_ids: Sequence[int],
    images_dir: Path | str,
    encode: ImageEncoder,
    batch_size: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> ArticleEmbeddings:
    """Encode every article that has an image; articles without one are skipped."""
    ids = [int(a) for a in article_ids if image_path(images_dir, a).exists()]
    chunks: list[np.ndarray] = []
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        chunks.append(np.asarray(encode([image_path(images_dir, a) for a in batch]), dtype=np.float32))
        if progress is not None:
            progress(min(start + batch_size, len(ids)), len(ids))
    vectors = np.concatenate(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)
    return ArticleEmbeddings(np.asarray(ids, dtype=np.int64), vectors)


def load_rgb(path: Path | str) -> Image.Image:
    """Open an image as upright RGB.

    Phones usually store photos sideways with an EXIF orientation tag, which
    Pillow ignores by default. Catalogue images have no tag and are unaffected.
    Raises ``ValueError`` for images over Pillow's decompression limit.
    """
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("image has too many pixels") from exc


def clip_image_encoder(model_name: str = DEFAULT_CLIP_MODEL, device: str | None = None) -> ImageEncoder:
    """Image encoder from a Hugging Face CLIP checkpoint (needs torch and transformers)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    @torch.inference_mode()
    def encode(paths: Sequence[Path]) -> np.ndarray:
        images = [load_rgb(p) for p in paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        return feats.float().cpu().numpy()

    return encode

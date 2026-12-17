"""HTTP API over :class:`recsys.serving.RecommendationService`.

    uvicorn recsys.api:app --port 8000        # loads $RECSYS_ARTIFACTS (default models/serving)

Endpoints:

- ``GET /recommend/{customer_id}?k=12``: precomputed ranker output, popular items for unknown customers
- ``POST /recommend/from-image`` (multipart ``image``, optional ``customer_id`` and ``k``):
  cold start from a reference photo, blended with the customer's list when known
- ``GET /health``

Customer ids are accepted either as the 64-character hex id from the Kaggle
files or as the int64 id used internally.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from recsys.serving import RecommendationService, Result

MAX_K = 100
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CONCURRENT_IMAGES = 2


class RecommendationResponse(BaseModel):
    """Response body for both recommendation endpoints."""

    customer_id: int | None
    strategy: str
    articles: list[int]


def parse_customer_id(raw: str) -> int:
    """Hex Kaggle id (last 16 hex digits, as in :func:`recsys.data.customer_hex_to_int`) or plain int64."""
    raw = raw.strip()
    if len(raw) == 64:
        try:
            value = int(raw[-16:], 16)
        except ValueError as exc:
            raise ValueError(f"invalid customer id {raw!r}") from exc
        return value - (1 << 64) if value >= 1 << 63 else value
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"invalid customer id {raw!r}") from exc


def _response(customer_id: int | None, result: Result) -> RecommendationResponse:
    return RecommendationResponse(customer_id=customer_id, strategy=result.strategy, articles=result.items)


def create_app(service: RecommendationService, max_concurrent_images: int = MAX_CONCURRENT_IMAGES) -> FastAPI:
    """Build the FastAPI app around a loaded service (tests pass a small in-memory one).

    Image encoding runs in worker threads so it does not block the event loop.
    At most ``max_concurrent_images`` run at once, since torch already uses
    several cores per image; further uploads wait without holding a thread.
    """
    app = FastAPI(title="fashion-recsys", version="0.1.0")
    app.state.service = service
    image_slots = asyncio.Semaphore(max_concurrent_images)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "customers": len(service.precomputed),
            "cold_start": service.cold is not None,
            "image_encoder": service.cold is not None and service.cold.encode is not None,
        }

    @app.get("/recommend/{customer_id}", response_model=RecommendationResponse)
    def recommend(customer_id: str, k: int = Query(12, ge=1, le=MAX_K)) -> RecommendationResponse:
        try:
            cid = parse_customer_id(customer_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _response(cid, service.for_customer(cid, k))

    @app.post("/recommend/from-image", response_model=RecommendationResponse)
    async def recommend_from_image(
        image: UploadFile = File(...),
        customer_id: str | None = Form(None),
        k: int = Form(12, ge=1, le=MAX_K),
    ) -> RecommendationResponse:
        if service.cold is None or service.cold.encode is None:
            raise HTTPException(status_code=503, detail="image recommendations are not available")
        try:
            cid = parse_customer_id(customer_id) if customer_id else None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        data = await image.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="image too large")
        suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
        try:
            async with image_slots:
                result = await run_in_threadpool(
                    service.from_image_bytes, data, k=k, customer_id=cid, suffix=suffix
                )
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"could not read image: {exc}") from exc
        return _response(cid, result)

    return app


def _default_app() -> FastAPI:
    directory = Path(os.environ.get("RECSYS_ARTIFACTS", "models/serving"))
    encode = None
    if os.environ.get("RECSYS_IMAGE_ENCODER", "clip") == "clip" and (directory / "embeddings.npz").exists():
        from recsys.embeddings import clip_image_encoder

        encode = clip_image_encoder()
    return create_app(RecommendationService.load(directory, encode=encode))


def __getattr__(name: str) -> Any:
    # build the default app lazily so importing the module (e.g. in tests) loads nothing
    if name == "app":
        return _default_app()
    raise AttributeError(name)

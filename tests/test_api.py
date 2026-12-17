import asyncio
import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from recsys.api import create_app, parse_customer_id  # noqa: E402
from recsys.coldstart import ImageColdStart  # noqa: E402
from recsys.data import customer_hex_to_int  # noqa: E402
from recsys.embeddings import ArticleEmbeddings  # noqa: E402
from recsys.serving import RecommendationService  # noqa: E402

HEX_ID = "00000dbacae5abe5e23885899a1fa44253a17956c6d1c3d25f88aa139fdfc657"


def _service(with_encoder: bool = True) -> RecommendationService:
    emb = ArticleEmbeddings(np.array([1, 2, 3, 4]), np.array([[1.0, 0.0], [0.9, 0.2], [0.2, 0.9], [0.0, 1.0]]))
    articles = pd.DataFrame({"article_id": [1, 2, 3, 4], "product_code": [1, 2, 3, 4]})
    tx = pd.DataFrame({"t_dat": pd.to_datetime(["2020-09-20"] * 4), "customer_id": [9] * 4, "article_id": [1, 2, 3, 4]})
    encode = (lambda paths: np.array([[0.0, 1.0]] * len(paths))) if with_encoder else None
    cold = ImageColdStart(emb, articles, encode=encode).fit(tx)
    return RecommendationService(
        popular=[4, 3, 2, 1], precomputed={7: [1, 2], parse_customer_id(HEX_ID): [3]},
        n_interactions={7: 1}, cold=cold,
    )


@pytest.fixture
def client():
    return TestClient(create_app(_service()))


def test_parse_customer_id_matches_data_loader():
    expected = int(customer_hex_to_int(pd.Series([HEX_ID]))[0])
    assert parse_customer_id(HEX_ID) == expected
    assert parse_customer_id(" 42 ") == 42
    assert parse_customer_id("-5") == -5
    with pytest.raises(ValueError):
        parse_customer_id("abc")
    with pytest.raises(ValueError):
        parse_customer_id("z" * 64)


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "customers": 2, "cold_start": True, "image_encoder": True}


def test_recommend_known_and_unknown(client):
    known = client.get("/recommend/7", params={"k": 3}).json()
    assert known == {"customer_id": 7, "strategy": "ranker", "articles": [1, 2, 4]}
    by_hex = client.get(f"/recommend/{HEX_ID}", params={"k": 1}).json()
    assert by_hex["articles"] == [3]
    unknown = client.get("/recommend/123", params={"k": 2}).json()
    assert unknown["strategy"] == "popular" and unknown["articles"] == [4, 3]


def test_recommend_validates_input(client):
    assert client.get("/recommend/not-an-id").status_code == 422
    assert client.get("/recommend/7", params={"k": 0}).status_code == 422
    assert client.get("/recommend/7", params={"k": 1000}).status_code == 422


def test_from_image(client):
    files = {"image": ("photo.jpg", b"jpeg bytes", "image/jpeg")}
    anon = client.post("/recommend/from-image", files=files, data={"k": "2"}).json()
    assert anon == {"customer_id": None, "strategy": "image", "articles": [4, 3]}
    known = client.post("/recommend/from-image", files=files, data={"k": "4", "customer_id": "7"}).json()
    assert known["strategy"] == "blend" and set(known["articles"]) == {1, 2, 3, 4}


def test_from_image_errors(client):
    empty = client.post("/recommend/from-image", files={"image": ("a.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400
    no_file = client.post("/recommend/from-image", data={"k": "2"})
    assert no_file.status_code == 422
    no_encoder = TestClient(create_app(_service(with_encoder=False)))
    resp = no_encoder.post("/recommend/from-image", files={"image": ("a.jpg", b"x", "image/jpeg")})
    assert resp.status_code == 503


def _upload(name: str = "a.jpg") -> dict:
    return {"image": (name, b"jpeg bytes", "image/jpeg")}


def test_other_requests_are_served_while_an_image_is_encoded():
    started, release = threading.Event(), threading.Event()
    released_in_time = []

    def slow_encode(paths):
        started.set()
        released_in_time.append(release.wait(timeout=5))
        return np.array([[0.0, 1.0]] * len(paths))

    service = _service()
    service.cold.encode = slow_encode

    async def run():
        transport = httpx.ASGITransport(app=create_app(service))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            upload = asyncio.create_task(c.post("/recommend/from-image", files=_upload()))
            while not started.is_set():
                await asyncio.sleep(0.01)
            health = await c.get("/health")
            release.set()
            return health, await upload

    health, uploaded = asyncio.run(run())
    assert health.status_code == 200 and uploaded.status_code == 200
    assert released_in_time == [True]


def test_image_encoding_concurrency_is_capped():
    lock = threading.Lock()
    running = peak = 0

    def encode(paths):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.03)
        with lock:
            running -= 1
        return np.array([[0.0, 1.0]] * len(paths))

    service = _service()
    service.cold.encode = encode

    async def run():
        transport = httpx.ASGITransport(app=create_app(service, max_concurrent_images=2))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            return await asyncio.gather(*(c.post("/recommend/from-image", files=_upload()) for _ in range(6)))

    assert [r.status_code for r in asyncio.run(run())] == [200] * 6
    assert peak == 2

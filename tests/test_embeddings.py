import numpy as np

from recsys.embeddings import ArticleEmbeddings, embed_articles, image_path


def test_image_path_layout(tmp_path):
    assert image_path(tmp_path, 108775015) == tmp_path / "010" / "0108775015.jpg"


def test_save_load_roundtrip(tmp_path):
    emb = ArticleEmbeddings(np.array([3, 1]), np.array([[3.0, 4.0], [0.0, 2.0]]))
    np.testing.assert_allclose(np.linalg.norm(emb.vectors, axis=1), 1.0, atol=1e-6)
    loaded = ArticleEmbeddings.load(emb.save(tmp_path / "e.npz"))
    assert loaded.article_ids.tolist() == [3, 1]
    np.testing.assert_allclose(loaded.vectors, emb.vectors, atol=1e-3)
    assert emb.subset([1, 7]).article_ids.tolist() == [1]


def test_embed_articles_skips_missing_images(tmp_path):
    for aid in (108775015, 108775044):
        p = image_path(tmp_path, aid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    calls = []

    def encode(paths):
        calls.append(len(paths))
        return np.ones((len(paths), 4))

    emb = embed_articles([108775015, 111, 108775044], tmp_path, encode, batch_size=1)
    assert emb.article_ids.tolist() == [108775015, 108775044]
    assert emb.dim == 4
    assert calls == [1, 1]


def test_embed_script_with_stub_encoder(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    import pandas as pd

    spec = importlib.util.spec_from_file_location("embed_images", Path(__file__).parents[1] / "scripts" / "embed_images.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    images = tmp_path / "images"
    for aid in (108775015, 108775044, 110065001):
        p = image_path(images, aid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    pd.DataFrame({"article_id": [108775015, 108775044, 110065001]}).to_csv(tmp_path / "articles.csv", index=False)
    monkeypatch.setattr(script, "clip_image_encoder", lambda *a, **k: (lambda paths: np.ones((len(paths), 8))))

    out, summary = tmp_path / "emb.npz", tmp_path / "summary.json"
    args = ["--articles", str(tmp_path / "articles.csv"), "--images-dir", str(images)]
    assert script.main(args + ["--out", str(out), "--summary", str(summary), "--batch-size", "2"]) == 0
    assert len(ArticleEmbeddings.load(out)) == 3
    assert json.loads(summary.read_text())["embedded"] == 3

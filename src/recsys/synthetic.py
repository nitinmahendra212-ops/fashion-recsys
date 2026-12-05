"""Small synthetic dataset with the same schema as the H&M tables.

Used by the tests and for quick smoke runs. The generator plants a few patterns
the real data has, so that baselines and candidate sources have something to find:

- skewed item popularity (Zipf-like)
- repurchases of the same article
- products sold in several colours (shared ``product_code``)
- age-segment preferences over product groups
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data import Dataset

PRODUCT_GROUPS = ["Garment Upper body", "Garment Lower body", "Garment Full body", "Accessories", "Shoes"]
PRODUCT_TYPES = {
    "Garment Upper body": ["T-shirt", "Blouse", "Sweater"],
    "Garment Lower body": ["Trousers", "Skirt", "Shorts"],
    "Garment Full body": ["Dress", "Jumpsuit"],
    "Accessories": ["Bag", "Scarf"],
    "Shoes": ["Sneakers", "Sandals"],
}
COLOURS = ["Black", "White", "Dark Blue", "Beige", "Red", "Green"]
FABRICS = ["cotton jersey", "linen", "denim", "viscose", "wool blend", "recycled polyester"]
FITS = ["regular fit", "relaxed fit", "slim fit", "oversized"]


def _make_articles(n_items: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    product_code = 100000
    while len(rows) < n_items:
        product_code += 1
        group = PRODUCT_GROUPS[rng.integers(len(PRODUCT_GROUPS))]
        ptype = PRODUCT_TYPES[group][rng.integers(len(PRODUCT_TYPES[group]))]
        fabric = FABRICS[rng.integers(len(FABRICS))]
        fit = FITS[rng.integers(len(FITS))]
        n_colours = int(rng.integers(1, 4))
        for colour in rng.choice(COLOURS, size=n_colours, replace=False):
            if len(rows) >= n_items:
                break
            rows.append(
                {
                    "article_id": product_code * 1000 + len(rows) % 1000,
                    "product_code": product_code,
                    "prod_name": f"{fit.title()} {ptype}",
                    "product_type_name": ptype,
                    "product_group_name": group,
                    "colour_group_name": str(colour),
                    "index_group_name": "Ladieswear" if rng.random() < 0.7 else "Menswear",
                    "garment_group_name": group.split()[-1],
                    "detail_desc": f"{fit.capitalize()} {ptype.lower()} in {fabric}.",
                }
            )
    df = pd.DataFrame(rows)
    df["article_id"] = df["article_id"].astype(np.int32)
    for col in ("product_type_name", "product_group_name", "colour_group_name", "index_group_name", "garment_group_name"):
        df[col] = df[col].astype("category")
    return df


def _make_customers(n_users: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "customer_id": np.arange(1, n_users + 1, dtype=np.int64) * 7919,
            "FN": rng.integers(0, 2, n_users).astype(np.int8),
            "Active": rng.integers(0, 2, n_users).astype(np.int8),
            "club_member_status": pd.Categorical(rng.choice(["ACTIVE", "PRE-CREATE"], n_users, p=[0.9, 0.1])),
            "fashion_news_frequency": pd.Categorical(rng.choice(["NONE", "Regularly"], n_users)),
            "age": rng.integers(16, 75, n_users).astype(np.float32),
            "postal_code": pd.Categorical([f"p{i % 50}" for i in range(n_users)]),
        }
    )
    return df


def make_sample_dataset(
    n_users: int = 300,
    n_items: int = 200,
    n_days: int = 56,
    purchases_per_user: float = 8.0,
    end_date: str = "2020-09-22",
    seed: int = 0,
) -> Dataset:
    """Generate a dataset in the same format :func:`recsys.data.load_dataset` returns."""
    rng = np.random.default_rng(seed)
    articles = _make_articles(n_items, rng)
    customers = _make_customers(n_users, rng)

    item_ids = articles["article_id"].to_numpy()
    groups = articles["product_group_name"].astype(str).to_numpy()
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.9
    popularity = popularity[rng.permutation(n_items)]

    # each age band favours one product group
    young = customers["age"].to_numpy() < 30
    favoured = {True: "Garment Upper body", False: "Garment Lower body"}

    end = pd.Timestamp(end_date)
    start = end - pd.Timedelta(days=n_days - 1)
    records: list[tuple[pd.Timestamp, int, int, float, int]] = []
    prices = rng.uniform(0.005, 0.08, n_items).astype(np.float32)

    for u, cid in enumerate(customers["customer_id"].to_numpy()):
        n = max(1, rng.poisson(purchases_per_user))
        weights = popularity * np.where(groups == favoured[bool(young[u])], 3.0, 1.0)
        weights = weights / weights.sum()
        days = np.sort(rng.integers(0, n_days, n))
        channel = int(rng.choice([1, 2], p=[0.3, 0.7]))
        bought: list[int] = []
        for d in days:
            if bought and rng.random() < 0.2:
                idx = bought[int(rng.integers(len(bought)))]
            else:
                idx = int(rng.choice(n_items, p=weights))
            bought.append(idx)
            records.append((start + pd.Timedelta(days=int(d)), int(cid), int(item_ids[idx]), float(prices[idx]), channel))

    tx = pd.DataFrame(records, columns=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
    tx = tx.astype({"customer_id": np.int64, "article_id": np.int32, "price": np.float32, "sales_channel_id": np.int8})
    tx = tx.sort_values(["t_dat", "customer_id"], kind="stable").reset_index(drop=True)
    return Dataset(transactions=tx, articles=articles, customers=customers)


def write_sample_csvs(out_dir: Path | str, **kwargs: object) -> Dataset:
    """Write a synthetic dataset as CSVs laid out like ``data/raw/``.

    Customer ids are written as zero-padded 64-char hex strings to match Kaggle.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = make_sample_dataset(**kwargs)  # type: ignore[arg-type]

    def to_hex(s: pd.Series) -> pd.Series:
        return s.map(lambda v: format(int(v), "064x"))

    tx = ds.transactions.copy()
    tx["customer_id"] = to_hex(tx["customer_id"])
    tx["t_dat"] = tx["t_dat"].dt.strftime("%Y-%m-%d")
    tx["article_id"] = tx["article_id"].map(lambda v: f"{v:010d}")
    tx.to_csv(out / "transactions_train.csv", index=False)

    arts = ds.articles.copy()
    arts["article_id"] = arts["article_id"].map(lambda v: f"{v:010d}")
    arts.to_csv(out / "articles.csv", index=False)

    cust = ds.customers.copy()
    cust["customer_id"] = to_hex(cust["customer_id"])
    cust.to_csv(out / "customers.csv", index=False)
    return ds


def make_image_embeddings(articles: pd.DataFrame, dim: int = 32, noise: float = 0.3, seed: int = 0):
    """Fake image embeddings: product type and colour directions plus noise.

    Colour variants of a product end up close together, and items of the same
    type are closer than unrelated ones, roughly like CLIP features.
    """
    from recsys.embeddings import ArticleEmbeddings

    rng = np.random.default_rng(seed)
    types = articles["product_type_name"].astype(str)
    colours = articles["colour_group_name"].astype(str)
    type_dirs = {t: rng.normal(size=dim) for t in sorted(types.unique())}
    colour_dirs = {c: rng.normal(size=dim) for c in sorted(colours.unique())}
    product_dirs = {p: rng.normal(size=dim) for p in sorted(articles["product_code"].unique())}
    vectors = np.stack(
        [
            2.0 * type_dirs[t] + 0.7 * colour_dirs[c] + product_dirs[p] + noise * rng.normal(size=dim)
            for t, c, p in zip(types, colours, articles["product_code"], strict=True)
        ]
    )
    return ArticleEmbeddings(articles["article_id"].to_numpy(), vectors)

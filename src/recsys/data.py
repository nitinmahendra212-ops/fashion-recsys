"""Load the H&M Personalized Fashion Recommendations tables with compact dtypes.

The raw transactions file is ~3.5 GB as CSV with string customer ids. Converting
the 64-char hex ids to int64 and downcasting the numeric columns brings it to
well under 1 GB in memory, which keeps the whole pipeline laptop-friendly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_CACHE_DIR = Path("data/processed")

TRANSACTIONS_FILE = "transactions_train.csv"
ARTICLES_FILE = "articles.csv"
CUSTOMERS_FILE = "customers.csv"

ARTICLE_CATEGORICALS = [
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_code",
    "index_name",
    "index_group_name",
    "section_name",
    "garment_group_name",
]


@dataclass
class Dataset:
    """The three H&M tables with compact dtypes and int64 customer ids."""

    transactions: pd.DataFrame
    articles: pd.DataFrame
    customers: pd.DataFrame


def customer_hex_to_int(ids: pd.Series) -> pd.Series:
    """Map 64-char hex customer ids to int64 using their last 16 hex digits.

    Collisions on the real dataset: none (1.37M customers vs 2^64 space).
    """
    as_uint = ids.str[-16:].apply(int, base=16).astype(np.uint64)
    return pd.Series(as_uint.to_numpy().view(np.int64), index=ids.index, name=ids.name)


def _ensure_int_ids(df: pd.DataFrame) -> pd.DataFrame:
    if df["customer_id"].dtype == object or pd.api.types.is_string_dtype(df["customer_id"]):
        df["customer_id"] = customer_hex_to_int(df["customer_id"])
    return df


def load_transactions(path: Path | str) -> pd.DataFrame:
    """Read ``transactions_train.csv`` with small dtypes and parsed dates."""
    df = pd.read_csv(
        path,
        dtype={"article_id": np.int32, "price": np.float32, "sales_channel_id": np.int8},
        parse_dates=["t_dat"],
    )
    df = _ensure_int_ids(df)
    return df[["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]]


def load_articles(path: Path | str) -> pd.DataFrame:
    """Read ``articles.csv``; text columns become categoricals, code columns small ints."""
    df = pd.read_csv(path, dtype={"article_id": np.int32})
    for col in ARTICLE_CATEGORICALS:
        if col in df:
            df[col] = df[col].astype("category")
    int_cols = [c for c in df.columns if c.endswith(("_no", "_code", "_id")) and c not in ("article_id", "index_code")]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    df["detail_desc"] = df.get("detail_desc", pd.Series("", index=df.index)).fillna("")
    return df


def load_customers(path: Path | str) -> pd.DataFrame:
    """Read ``customers.csv`` with missing flags filled and int64 customer ids."""
    df = pd.read_csv(path)
    df = _ensure_int_ids(df)
    df["age"] = df["age"].astype(np.float32)
    df["FN"] = df["FN"].fillna(0).astype(np.int8)
    df["Active"] = df["Active"].fillna(0).astype(np.int8)
    for col in ("club_member_status", "fashion_news_frequency", "postal_code"):
        df[col] = df[col].astype("category")
    return df


def load_dataset(raw_dir: Path | str = DEFAULT_RAW_DIR, cache_dir: Path | str | None = DEFAULT_CACHE_DIR) -> Dataset:
    """Load all three tables, using a parquet cache when ``cache_dir`` is set."""
    raw_dir = Path(raw_dir)
    loaders = {
        "transactions": (TRANSACTIONS_FILE, load_transactions),
        "articles": (ARTICLES_FILE, load_articles),
        "customers": (CUSTOMERS_FILE, load_customers),
    }
    tables: dict[str, pd.DataFrame] = {}
    for name, (fname, loader) in loaders.items():
        cached = Path(cache_dir) / f"{name}.parquet" if cache_dir is not None else None
        if cached is not None and cached.exists():
            tables[name] = pd.read_parquet(cached)
            continue
        df = loader(raw_dir / fname)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cached, index=False)
        tables[name] = df
    return Dataset(**tables)


def memory_mb(df: pd.DataFrame) -> float:
    """Deep memory usage of a frame in MB."""
    return float(df.memory_usage(deep=True).sum() / 1e6)

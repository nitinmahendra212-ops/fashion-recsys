"""List variety metrics and a per-product cap for the final recommendations.

MAP only looks at hits, so it cannot tell a varied list from twelve colours of
the same t-shirt, or a personalised model from one that shows everybody the
same bestsellers. The metrics here are computed on the recommendations alone
and are meant to be read next to MAP, not instead of it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

from recsys.baselines import Recommendations

Recs = Mapping[int, Sequence[int]]


def article_attribute(articles: pd.DataFrame, column: str) -> dict[int, Hashable]:
    """``{article_id: value}`` for one article column, without missing values."""
    known = articles[["article_id", column]].dropna()
    return dict(zip(known["article_id"].astype(int).tolist(), known[column].tolist(), strict=True))


def cap_per_product(
    recs: Recs, product_of: Mapping[int, Hashable], max_per_product: int = 1, k: int = 12
) -> Recommendations:
    """Top ``k`` per customer with at most ``max_per_product`` articles of one product.

    Pass lists longer than ``k`` so there is something to promote. The cap is
    soft: if a list runs out of other products, the skipped articles fill the
    remaining slots in their original order, since another colour of a relevant
    product is a better guess than a generic bestseller. Articles without a
    known product count as their own product.
    """
    if max_per_product < 1:
        raise ValueError("max_per_product must be at least 1")
    out: Recommendations = {}
    for customer, items in recs.items():
        used: Counter[Hashable] = Counter()
        kept: list[int] = []
        skipped: list[int] = []
        for item in dict.fromkeys(int(a) for a in items):
            if len(kept) == k:
                break
            product = product_of.get(item, ("article", item))
            if used[product] < max_per_product:
                used[product] += 1
                kept.append(item)
            else:
                skipped.append(item)
        out[int(customer)] = kept + skipped[: k - len(kept)]
    return out


def variety_at_k(items: Sequence[int], value_of: Mapping[int, Hashable], k: int = 12) -> float:
    """Distinct attribute values divided by list length; 1.0 means no value repeats."""
    top = [int(a) for a in items[:k]]
    if not top:
        return 0.0
    return len({value_of.get(a, ("article", a)) for a in top}) / len(top)


def list_diversity(
    recs: Recs,
    product_of: Mapping[int, Hashable],
    type_of: Mapping[int, Hashable],
    catalogue: Collection[int],
    k: int = 12,
) -> dict[str, float]:
    """Variety within lists and spread across the catalogue.

    ``product_variety`` and ``type_variety`` are means over customers with a
    non-empty list. ``catalogue_coverage`` is the share of ``catalogue`` (the
    articles that could have been shown) recommended to at least one customer.
    """
    lists = [items[:k] for items in recs.values() if len(items)]
    shown = {int(a) for items in lists for a in items}
    pool = {int(a) for a in catalogue}
    return {
        "product_variety": float(np.mean([variety_at_k(i, product_of, k) for i in lists])) if lists else 0.0,
        "type_variety": float(np.mean([variety_at_k(i, type_of, k) for i in lists])) if lists else 0.0,
        "catalogue_coverage": len(shown & pool) / len(pool) if pool else 0.0,
        "distinct_articles": float(len(shown)),
    }

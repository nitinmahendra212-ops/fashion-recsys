import pandas as pd
import pytest

from recsys.diversity import article_attribute, cap_per_product, list_diversity, variety_at_k

# articles 11-13 are colours of product 1, 21-22 of product 2, 31 of product 3
PRODUCT = {11: 1, 12: 1, 13: 1, 21: 2, 22: 2, 31: 3}
TYPE = {11: "top", 12: "top", 13: "top", 21: "top", 22: "top", 31: "dress"}


def test_cap_promotes_other_products_in_order():
    recs = {1: [11, 12, 13, 21, 22, 31]}
    assert cap_per_product(recs, PRODUCT, 1, k=3) == {1: [11, 21, 31]}
    assert cap_per_product(recs, PRODUCT, 2, k=4) == {1: [11, 12, 21, 22]}


def test_cap_backfills_with_skipped_articles():
    assert cap_per_product({1: [11, 12, 13, 21]}, PRODUCT, 1, k=4) == {1: [11, 21, 12, 13]}
    assert cap_per_product({1: [11, 12]}, PRODUCT, 1, k=4) == {1: [11, 12]}


def test_cap_larger_than_any_product_keeps_the_ranking():
    items = [12, 21, 11, 31, 13]
    assert cap_per_product({1: items}, PRODUCT, 5, k=4) == {1: items[:4]}


def test_cap_handles_unknown_products_duplicates_and_empty_lists():
    # 1 is an unknown article whose id equals a product code
    recs = {1: [1, 11, 11, 99, 12], 2: []}
    assert cap_per_product(recs, PRODUCT, 1, k=3) == {1: [1, 11, 99], 2: []}


def test_cap_rejects_zero():
    with pytest.raises(ValueError):
        cap_per_product({1: [11]}, PRODUCT, 0)


def test_variety_counts_only_top_k():
    assert variety_at_k([11, 12, 21, 31], PRODUCT, k=4) == 0.75
    assert variety_at_k([11, 12, 21, 31], PRODUCT, k=2) == 0.5
    assert variety_at_k([], PRODUCT) == 0.0


def test_list_diversity():
    recs = {1: [11, 12], 2: [11, 31], 3: []}
    d = list_diversity(recs, PRODUCT, TYPE, catalogue=[11, 12, 21, 31], k=12)
    assert d["product_variety"] == pytest.approx(0.75)
    assert d["type_variety"] == pytest.approx(0.75)
    assert d["catalogue_coverage"] == pytest.approx(0.75)
    assert d["distinct_articles"] == 3


def test_list_diversity_empty():
    assert set(list_diversity({}, PRODUCT, TYPE, catalogue=[]).values()) == {0.0}


def test_article_attribute_skips_missing_values():
    articles = pd.DataFrame({"article_id": [11, 12], "product_type_name": pd.Categorical(["Top", None])})
    assert article_attribute(articles, "product_type_name") == {11: "Top"}


def test_cap_raises_product_variety_on_sample(sample):
    product_of = article_attribute(sample.articles, "product_code")
    ids = sample.articles["article_id"].astype(int).tolist()
    recs = {c: ids[c : c + 40] for c in range(20)}
    top = {c: items[:12] for c, items in recs.items()}
    capped = cap_per_product(recs, product_of, 1)
    assert all(len(items) == 12 for items in capped.values())
    before = list_diversity(top, product_of, {}, ids)["product_variety"]
    assert list_diversity(capped, product_of, {}, ids)["product_variety"] == 1.0 > before

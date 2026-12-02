# fashion-recsys

Outfit recommendations based on what a user has browsed and bought.

I'm building this to work out how recommendations should work for a custom tailoring marketplace, where most users are new and often start from a reference photo rather than a purchase history. It's developed on the public H&M Personalized Fashion Recommendations dataset so it can be benchmarked properly.

## Approach

Two stages, the same split most retail recommenders use:

1. **Candidate generation** – pull ~100 likely items per user from several sources:
   - items frequently bought together
   - items similar to what the user recently interacted with
   - trending items within the user's segment
   - image/text embedding similarity (also used for cold-start users)
2. **Ranking** – a LightGBM LambdaRank model scores the candidates using recency, frequency, price band, category affinity and similarity features.

A sequential transformer model (SASRec-style) is added as an extra candidate source and compared against the classic pipeline.

## Evaluation

Time-based split: train on earlier weeks, evaluate on the final week. Metrics: MAP@12, Recall@12, NDCG@12.

## Project layout

```
src/recsys/     package code (candidates/, ranking/)
tests/          unit tests (run on small sample data)
notebooks/      Colab notebooks and result plots
scripts/        end-to-end runs that write results/*.json
data/           local data (not committed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Download the dataset from Kaggle (`h-and-m-personalized-fashion-recommendations`) into `data/raw/`. Only the three CSVs are needed (`transactions_train.csv`, `articles.csv`, `customers.csv`); the image folder is only used for the image-embedding candidates.

```bash
kaggle competitions download -c h-and-m-personalized-fashion-recommendations \
    -f transactions_train.csv -f articles.csv -f customers.csv -p data/raw
```

## Usage

```python
from recsys.data import load_dataset
from recsys.split import time_split
from recsys.metrics import evaluate

ds = load_dataset("data/raw")          # first call writes a parquet cache to data/processed/
split = time_split(ds.transactions)    # last 7 days held out
truth = split.ground_truth()           # {customer_id: [article_id, ...]}
print(evaluate(truth, my_recs))        # map@12, recall@12, ndcg@12, coverage
```

### Baselines

```bash
python scripts/run_baselines.py            # full data, writes results/baselines.json
python scripts/run_baselines.py --sample   # synthetic data, runs in a second
```

Runs global popularity, last-week popularity and repurchase-then-popular against the validation week and records metrics, timings, dataset size and hardware.

### Candidate sources

```python
from recsys.candidates.cooccurrence import CooccurrenceCandidates
from recsys.candidates.trending import SegmentTrendingCandidates
from recsys.candidates.attributes import AttributeSimilarityCandidates
from recsys.candidates.merge import merge_candidates, candidate_recall_report

sources = [
    CooccurrenceCandidates(window_days=28),
    SegmentTrendingCandidates(ds.customers),
    AttributeSimilarityCandidates(ds.articles),
]
frames = [s.fit(split.train).generate(truth.keys(), n=50) for s in sources]
merged = merge_candidates(frames)              # one row per (customer, article), score/rank per source
print(candidate_recall_report(merged, truth))  # recall per source, union, union@N
```

Every source returns `customer_id, article_id, score, rank, source`.

| Source | What it returns |
|---|---|
| `repurchase` | the customer's own purchases from the last 4 weeks, recency weighted |
| `cooc` | items bought by the same customer within 7 days of each other, weighted by P(j \| i) and seeded by the customer's recent purchases |
| `trending` | recency-weighted bestsellers within the customer's age band and preferred channel |
| `attr` | TF-IDF (unigrams + bigrams) over product type, colour, section and description; cosine neighbours of recent purchases among items sold in the last 4 weeks; colour variants of the same product are damped |
| `image` | CLIP ViT-B/32 image embeddings, exact inner-product FAISS index over the same recent pool |

The item-to-item sources (`cooc`, `attr`, `image`) share one scoring rule: a candidate's score is the sum over the customer's recent purchases of recency weight times item similarity. Restricting neighbours to recently sold items matters: most of the 105k articles are out of the range by the validation week.

The merged candidate set is the ceiling for the ranker, so its recall is tracked on its own:

```bash
python scripts/candidate_report.py            # full data, writes results/candidates.json
python scripts/candidate_report.py --sample   # synthetic data
```

### Ranking

The ranker scores the merged candidates with LightGBM LambdaRank. Training data comes from the weeks before validation, each built the same way the validation week is: candidates and features from transactions strictly before the week, label 1 if the customer bought the article during it.

```python
from recsys.ranking.features import build_week, stack_weeks
from recsys.ranking.ranker import LambdaRanker

args = (ds.transactions, ds.articles, ds.customers, sources)
train = stack_weeks([build_week(*args, shift_weeks=w, max_users=150_000) for w in (2, 3, 4)])
stop = build_week(*args, shift_weeks=1, max_users=150_000)   # early stopping
valid = build_week(*args, shift_weeks=0)

model = LambdaRanker().fit(train, stop.frame)
print(model.evaluate(valid.frame, valid.truth, popular))      # popular items fill customers without candidates
```

Features (about 50, all computed from history before the target week):

| Group | Examples |
|---|---|
| candidate | score and rank from each source, `n_sources`, `best_rank` |
| user | purchases (all / 7d / 28d), days since last purchase, mean and max price, online share, repeat share, age |
| item | sales and distinct buyers (all / 7d / 28d), weekly trend, days since first and last sale, mean price and last-week discount, repurchase rate, mean buyer age, product type / group / colour codes |
| user-item | times bought, days since bought, share of the user's purchases in the item's product group / type / colour, item price vs user's mean price, user age vs buyer age |

Queries (one per week and customer) without any positive are dropped from training, since they carry no ranking signal.

```bash
python scripts/train_ranker.py            # writes results/ranker.json, results/feature_importance.{json,png}
python scripts/train_ranker.py --sample   # synthetic data
python scripts/tune_ranker.py --trials 40 # Optuna search, writes results/ranker_tuning.json
python scripts/train_ranker.py --params results/ranker_tuning.json
```

`results/ranker.json` compares the ranker with the raw candidate order (`best_rank`) and last-week popularity on the same customers. Feature importance is reported as LightGBM gain and as mean |SHAP| on the validation candidates (LightGBM's built-in TreeSHAP via `pred_contrib`), with the sign of the correlation between feature value and SHAP value.

Tuning searches learning rate, tree size, regularisation, sampling and the LambdaRank truncation level, scoring MAP@12 on the week before validation so the validation week is never used for model selection. `--max-users` keeps each trial to a few minutes on a laptop.

### Image embeddings

The image source needs `data/processed/clip_embeddings.npz`. The image archive is ~30 GB, so this is easiest on Colab with [notebooks/image_embeddings.ipynb](notebooks/image_embeddings.ipynb) (T4 GPU, saves the file to Drive). Locally:

```bash
pip install -r requirements-vision.txt
python scripts/embed_images.py --images-dir data/raw/images
```

Customer ids are stored as int64 (last 16 hex digits of the Kaggle id) and the transactions table drops from ~3.5 GB of CSV to well under 1 GB in memory.

For tests and quick experiments, `recsys.synthetic.make_sample_dataset()` returns a small dataset with the same schema, with skewed popularity, repurchases and segment preferences built in.

## Results

Validation week 2020-09-16 to 2020-09-22, all customers with a purchase in that week.

| Model | MAP@12 | Recall@12 | NDCG@12 |
|---|---|---|---|
| Popularity (all history) | – | – | – |
| Popularity (last week) | – | – | – |
| Repurchase + popularity | – | – | – |
| Candidates in source order | – | – | – |
| Candidates + LightGBM ranker | – | – | – |
| + Optuna-tuned parameters | – | – | – |
| + SASRec candidates | – | – | – |

Candidate recall on the same week (50 per source):

| Source | Recall | Avg candidates per user |
|---|---|---|
| repurchase | – | – |
| cooc | – | – |
| trending | – | – |
| attr | – | – |
| image | – | – |
| union | – | – |

Top ranker features by mean |SHAP|: to be added from `results/feature_importance.json`.

Numbers to be filled in from `results/` once the full-data runs are done.

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).

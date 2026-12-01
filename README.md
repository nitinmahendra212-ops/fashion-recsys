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
src/recsys/     package code
tests/          unit tests (run on small sample data)
notebooks/      exploration and result plots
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
| Candidates + LightGBM ranker | – | – | – |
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

Numbers to be filled in from `results/` once the full-data runs are done.

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).

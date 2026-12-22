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

## Architecture

```mermaid
flowchart LR
    T[transactions] --> S[time split]
    A[articles] --> S
    C[customers] --> S
    S --> R1[repurchase]
    S --> R2[co-occurrence]
    S --> R3[segment trending]
    S --> R4[TF-IDF attributes]
    IMG[CLIP embeddings + FAISS] --> R5[image similarity]
    S --> R6[SASRec]
    R1 & R2 & R3 & R4 & R5 & R6 --> M[merge candidates]
    M --> F[user / item / user-item features]
    F --> L[LightGBM LambdaRank]
    L --> TOP[top 12 per customer]
    TOP --> API[FastAPI]
    REF[reference photo] --> CS[image cold start]
    IMG --> CS
    CS --> B[rank-fusion blend]
    TOP --> B
    B --> API
```

Offline, every script writes a summary JSON to `results/`; `scripts/make_report.py` turns those into the tables below. Online, the API serves precomputed ranker lists for known customers and runs the image path per request.

## Evaluation

The Kaggle test set is the week after the data ends, so offline evaluation copies that setup with `recsys.split.time_split`:

- **Validation week**: the last 7 calendar days of `transactions_train.csv` (2020-09-16 to 2020-09-22). Everything before is training history; nothing from the validation week leaks into candidates or features.
- **Ranker training weeks**: `shift_weeks=1, 2, 3` move the same 7-day window back one week at a time (`--train-weeks` in `train_ranker.py`). Each week gets candidates and features built only from the history before it, then labels from the week itself. Groups are (week, customer), so a customer active in several weeks gives several queries.
- **History window**: `train_days` / `--history-days` caps how far back candidates and features look (180 days by default for the ranker; the baselines use the full history unless `--train-days` is set). Old transactions mostly add noise and memory for fashion, where assortments turn over every season.
- **Ground truth**: distinct articles a customer bought in the target week. Customers with no purchase that week are not scored, as in the competition.

Metrics, all at k=12 and averaged over customers with a purchase in the target week:

| Metric | Definition | Why it is here |
|---|---|---|
| MAP@12 | AP normalised by `min(len(truth), 12)`, Kaggle definition | the competition metric; rewards getting hits near the top |
| Recall@12 | share of the customer's purchases found in the list | easier to read; also used per candidate source |
| NDCG@12 | binary relevance, log2 discount | position-aware check that does not depend on Kaggle's normalisation |

Duplicate predictions count once, and a customer with no predictions scores 0, so coverage gaps show up in the metric instead of being skipped. `recsys.significance` adds paired bootstrap intervals when comparing two models on the same customers.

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

The script also splits MAP@12 by how many purchases each validation customer made in the training window (`0`, `1-4`, `5-19`, `20+`) and stores it under `by_segment`. Repurchase only pays off for customers with history, so the split shows where each model earns its score. The same breakdown works for any recommender:

```python
from recsys.segments import activity_segments, evaluate_by_segment

segments = activity_segments(split.train, list(truth))
evaluate_by_segment(truth, my_recs, segments)   # {"0": {...}, "1-4": {...}, ...}
```

### Comparing two models

Most customers score 0 on MAP@12 whichever model is used, so a small difference in the mean can be noise. `recsys.significance` resamples customers and gives a 95% interval for the per-customer difference between two models:

```python
from recsys.significance import paired_bootstrap

res = paired_bootstrap(truth, ranker_recs, popular_recs)   # both evaluated on the same customers
print(res.diff, res.ci_low, res.ci_high, res.significant)
```

`train_ranker.py` stores this under `ranker_vs` for the ranker against the candidate order and last-week popularity. The interval covers which customers happened to shop in the validation week, not week-to-week variation or training seeds.

### List variety

H&M gives every colour its own article id, so an accurate list can still be one t-shirt in six colours. `recsys.diversity` measures this on the recommendations alone and can cap the number of articles per product:

```python
from recsys.diversity import article_attribute, cap_per_product, list_diversity

product_of = article_attribute(ds.articles, "product_code")
type_of = article_attribute(ds.articles, "product_type_name")
capped = cap_per_product(deep_recs, product_of, max_per_product=2, k=12)   # deep_recs: more than 12 per customer
list_diversity(capped, product_of, type_of, catalogue=recent_article_ids)
```

| Metric | Meaning |
|---|---|
| `product_variety` | distinct products / list length, averaged over customers (1.0 = no product repeats) |
| `type_variety` | the same for product types (dress, trousers, ...) |
| `catalogue_coverage` | share of the articles sold in the last 4 weeks that at least one customer is shown |

`train_ranker.py` stores these under `diversity`, and under `product_cap` the metrics with at most 1 or 2 articles per product, including the bootstrap interval for the MAP@12 change against the uncapped ranker. The API serves uncapped lists for now: whether the cap is worth its cost depends on the full-data numbers.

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
python scripts/train_ranker.py --params results/ranker_tuning.json --out results/ranker_tuned.json
```

`results/ranker.json` compares the ranker with the raw candidate order (`best_rank`) and last-week popularity on the same customers. Feature importance is reported as LightGBM gain and as mean |SHAP| on the validation candidates (LightGBM's built-in TreeSHAP via `pred_contrib`), with the sign of the correlation between feature value and SHAP value.

Tuning searches learning rate, tree size, regularisation, sampling and the LambdaRank truncation level, scoring MAP@12 on the week before validation so the validation week is never used for model selection. `--max-users` keeps each trial to a few minutes on a laptop.

### Sequential model (SASRec)

`recsys.sequential` is a SASRec-style model: each customer's purchases in date order go through a 2-layer causal transformer (64-d, 2 heads, last 50 items), and the output at the last position is scored against the item embedding table to predict the next purchase. Training uses sampled softmax against 512 shared random negatives per batch; a full softmax over ~40k recent articles at every position does not fit in laptop memory, and the single-negative binary loss from the original paper learns much more slowly.

```python
from recsys.sequential import SASRecCandidates, SASRecConfig

sasrec = SASRecCandidates(config=SASRecConfig(epochs=5), train_days=180, device="auto").fit(split.train)
cands = sasrec.generate(truth.keys(), n=50)    # same columns as the other sources
recs = sasrec.recommend(truth.keys(), k=12)    # or use it as a standalone recommender
```

Like the other item-to-item sources it only scores articles sold in the last 4 weeks.

```bash
python scripts/train_sasrec.py                 # writes results/sasrec.json, models/sasrec.pt
python scripts/train_sasrec.py --device mps    # cuda / mps if available; CPU works, just slower
python scripts/train_ranker.py --sasrec --out results/ranker_sasrec.json
```

`train_sasrec.py` reports SASRec on its own against last-week popularity, and candidate recall of the union with and without SASRec. In the ranker, SASRec is trained once on the history before the oldest training week and then only its input sequences are refreshed week by week, so no training week is scored by a model that saw its labels and the feature build stays one training run.

### Cold start from a reference image

A new customer with no history can upload one photo. `ImageColdStart` embeds it with the same CLIP model, searches the recent-article FAISS pool, adds a small popularity prior and keeps one colour variant per product:

```python
from recsys.coldstart import ImageColdStart
from recsys.embeddings import ArticleEmbeddings, clip_image_encoder

cold = ImageColdStart(ArticleEmbeddings.load("data/processed/clip_embeddings.npz"), ds.articles,
                      encode=clip_image_encoder()).fit(ds.transactions)
cold.from_image("reference.jpg", k=12)   # article_id, similarity, popularity, score
```

Offline it is evaluated with a proxy: for validation customers with at least two distinct purchases, the first article bought that week stands in for the photo and the others are the targets.

```bash
python scripts/eval_coldstart.py     # grid over popularity weight and colour-variant limit, writes results/coldstart.json
```

### Blending as purchases accumulate

Once a cold-start customer starts buying, the history-based pipeline gradually takes over from the reference photo. Rather than switching at a fixed count, `recsys.blend` merges the two ranked lists with weighted reciprocal-rank fusion, the history list weighted `n / (n + half_point)` after `n` distinct purchases (equal weight at `n = half_point`, default 3). Rank fusion avoids calibrating cosine similarity against ranker scores.

```python
from recsys.blend import blend

blend(image_items, history_items, n_interactions=2, k=12)
```

```bash
python scripts/eval_blend.py     # writes results/blend.json
```

The evaluation reuses the reference-photo proxy on customers with at least 10 earlier purchases, cuts their history to the last `n` articles (0, 1, 2, 3, 5, 10), refits the candidate sources, and compares image only, history only and the blend for a few values of `half_point`.

### API

Known customers get lists precomputed offline with the trained ranker; image requests run CLIP and the FAISS search per request and, when a customer id is passed, are blended with that customer's list.

```bash
python scripts/train_ranker.py                   # models/ranker.txt
python scripts/build_serving.py                  # models/serving/ for customers active in the last 90 days
uvicorn recsys.api:app --port 8000               # reads $RECSYS_ARTIFACTS, default models/serving
```

```bash
curl localhost:8000/recommend/00000dbacae5abe5e23885899a1fa44253a17956c6d1c3d25f88aa139fdfc657?k=12
curl -F image=@reference.jpg -F k=12 localhost:8000/recommend/from-image
curl -F image=@reference.jpg -F customer_id=<id> localhost:8000/recommend/from-image
```

| Endpoint | Returns |
|---|---|
| `GET /recommend/{customer_id}` | ranker list (`strategy: ranker`), or last-week bestsellers for unknown customers (`popular`) |
| `POST /recommend/from-image` | `image` for anonymous requests, `blend` when `customer_id` has a precomputed list |
| `GET /health` | number of customers loaded, whether cold start and the image encoder are available |

`build_serving.py` scores customers in batches (`--batch-size`, default 50,000) to bound memory. Item features are computed once and shared by all batches; user features only read the purchases of the customers in the batch. A smaller batch size reduces the memory needed per batch and does not change the lists.

Customer ids can be the hex ids from the Kaggle files or the int64 ids used internally. Image encoding runs in worker threads, two at a time, so lookups for known customers stay fast while photos are processed. `RECSYS_IMAGE_ENCODER=none` skips loading CLIP (the image endpoint then returns 503). `python scripts/build_serving.py --sample` builds a small artifact directory from synthetic data for trying the API without the dataset.

With Docker (CPU-only torch; the artifact directory is mounted, not baked in):

```bash
docker build -t fashion-recsys .
docker run -p 8000:8000 -v $PWD/models/serving:/app/models/serving fashion-recsys
```

CI runs the tests and then builds the image and smoke-tests the API against a tiny artifact directory.

### Image embeddings

The image source needs `data/processed/clip_embeddings.npz`. The image archive is ~30 GB, so this is easiest on Colab with [notebooks/image_embeddings.ipynb](notebooks/image_embeddings.ipynb) (T4 GPU, saves the file to Drive). Locally:

```bash
pip install -r requirements-vision.txt
python scripts/embed_images.py --images-dir data/raw/images
```

Customer ids are stored as int64 (last 16 hex digits of the Kaggle id) and the transactions table drops from ~3.5 GB of CSV to well under 1 GB in memory.

For tests and quick experiments, `recsys.synthetic.make_sample_dataset()` returns a small dataset with the same schema, with skewed popularity, repurchases and segment preferences built in.

## Results

Tables and plots below are generated from the JSON files in `results/` by `python scripts/make_report.py`; rerun it after adding a new result file. Plots go to `results/plots/`.

Full set of runs, in order (CPU, laptop; image embeddings come from the Colab notebook first):

```bash
python scripts/run_baselines.py
python scripts/candidate_report.py
python scripts/train_ranker.py
python scripts/tune_ranker.py --trials 40
python scripts/train_ranker.py --params results/ranker_tuning.json --out results/ranker_tuned.json \
    --importance-out results/feature_importance_tuned.json
python scripts/train_sasrec.py
python scripts/train_ranker.py --sasrec --out results/ranker_sasrec.json \
    --importance-out results/feature_importance_sasrec.json
python scripts/eval_coldstart.py
python scripts/eval_blend.py
python scripts/make_report.py
```

<!-- results:start -->
Validation week 2020-09-16 to 2020-09-22, all customers with a purchase in that week.

| Model | MAP@12 | Recall@12 | NDCG@12 |
|---|---|---|---|
| Popularity (all history) | 0.0029 | 0.0077 | 0.0053 |
| Popularity (last week) | 0.0087 | 0.0255 | 0.0158 |
| Repurchase + popularity | 0.0261 | 0.0537 | 0.0379 |
| Candidates in source order | 0.0188 | 0.0523 | 0.0315 |
| Candidates + LightGBM ranker | 0.0312 | 0.0666 | 0.0461 |
| + Optuna-tuned parameters | 0.0316 | 0.0666 | 0.0464 |
| + SASRec candidates | 0.0331 | 0.0695 | 0.0485 |
| SASRec alone | 0.0206 | 0.0426 | 0.0301 |

Ranker gain per customer, paired bootstrap over customers:

| Ranker vs | MAP@12 difference | 95% CI |
|---|---|---|
| Candidates in source order | +0.0124 | [+0.0115, +0.0131] |
| Popularity (last week) | +0.0224 | [+0.0214, +0.0235] |

Variety of the top 12 (definitions under Usage, List variety):

| Model | MAP@12 | Product variety | Type variety | Catalogue coverage |
|---|---|---|---|---|
| Popularity (last week) | 0.0088 | 0.9167 | 0.5000 | 0.0004 |
| Ranker | 0.0312 | 0.8653 | 0.4659 | 0.4313 |
| Ranker, max 2 per product | 0.0304 | 0.8961 | 0.4790 | 0.4289 |
| Ranker, max 1 per product | 0.0284 | 1.0000 | 0.5202 | 0.4235 |

Candidate recall on the same week (50 per source):

| Source | Recall | Avg candidates per user |
|---|---|---|
| repurchase | 0.033 | 5.0 |
| cooc | 0.047 | 41.8 |
| trending | 0.085 | 50.0 |
| attr | 0.024 | 42.0 |
| image | 0.011 | 42.5 |
| sasrec | 0.079 | 50.0 |
| union (without sasrec) | 0.150 | 100.3 |
| union (with sasrec) | 0.178 | 136.6 |

Cold start from one reference image (validation-week customers with 2+ purchases, history ignored):

| Model | MAP@12 | Recall@12 |
|---|---|---|
| Popularity (last week) | 0.0060 | 0.0221 |
| Image similarity | 0.0102 | 0.0274 |
| + popularity prior, one colour per product (weight 0.2) | 0.0206 | 0.0511 |

Blend vs history length (MAP@12, same customers at every step):

| Purchases n | Image only | History only | Blend (half_point 3) |
|---|---|---|---|
| 0 | 0.0182 | 0.0064 | 0.0182 |
| 1 | 0.0182 | 0.0099 | 0.0184 |
| 2 | 0.0182 | 0.0128 | 0.0196 |
| 3 | 0.0182 | 0.0147 | 0.0208 |
| 5 | 0.0182 | 0.0159 | 0.0176 |
| 10 | 0.0182 | 0.0170 | 0.0176 |

Top ranker features by mean |SHAP| on the validation candidates (direction: sign of the correlation between feature value and SHAP value):

| Feature | Mean abs SHAP | Gain share | Direction |
|---|---|---|---|
| `i_n_7d` | 0.3985 | 0.0994 | + |
| `u_days_since_last` | 0.2574 | 0.0576 | + |
| `i_buyers_7d` | 0.2068 | 0.0325 | + |
| `i_trend` | 0.1374 | 0.0315 | + |
| `i_n_28d` | 0.0976 | 0.0129 | + |
| `best_rank` | 0.0837 | 0.0422 | − |
| `ui_price_ratio` | 0.0736 | 0.0230 | + |
| `ui_type_share` | 0.0725 | 0.0143 | + |
| `cooc_score` | 0.0680 | 0.0288 | + |
| `i_days_since_first` | 0.0631 | 0.0184 | − |

![models](results/plots/models.png)

![blend](results/plots/blend.png)

![candidates](results/plots/candidates.png)

![feature importance](results/feature_importance.png)

Runs:

- `baselines.json`, hm-personalized-fashion, 31,788,324 transactions, 2.1 min, 8 CPUs, ? GB RAM
- `blend.json`, hm-personalized-fashion, 10.6 min, 4 CPUs, 33.7 GB RAM
- `candidates.json`, hm-personalized-fashion, 31,788,324 transactions, 5.2 min, 4 CPUs, 33.7 GB RAM
- `coldstart.json`, hm-personalized-fashion, 98.8 min, 4 CPUs, 33.7 GB RAM
- `ranker.json`, hm-personalized-fashion, 31,788,324 transactions, 13.1 min, 4 CPUs, 33.7 GB RAM
- `ranker_sasrec.json`, hm-personalized-fashion, 31,788,324 transactions, 18.0 min, 4 CPUs, 33.7 GB RAM
- `ranker_tuned.json`, hm-personalized-fashion, 31,788,324 transactions, 9.6 min, 8 CPUs, ? GB RAM
- `ranker_tuning.json`, hm-personalized-fashion, 53.5 min, 8 CPUs, ? GB RAM
- `sasrec.json`, hm-personalized-fashion, 31,788,324 transactions, 6.3 min, 4 CPUs, 33.7 GB RAM
<!-- results:end -->

## Status

Code complete; full-data numbers are being filled in. See [ROADMAP.md](ROADMAP.md).

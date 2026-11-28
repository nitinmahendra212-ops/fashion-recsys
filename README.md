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

Download the dataset from Kaggle (`h-and-m-personalized-fashion-recommendations`) into `data/raw/`.

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).

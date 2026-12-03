# Roadmap

## Data
- [x] Data loading module for transactions, articles and customers (with dtype optimisation)
- [x] Small synthetic sample dataset generator for tests
- [x] Time-based train/validation split utility
- [x] Evaluation metrics: MAP@12, Recall@12, NDCG@12 with tests

## Baselines
- [x] Popularity baseline (global and recent-weeks)
- [x] Repurchase baseline (user's own recent items)
- [x] Evaluation script that runs any recommender against the validation week

## Candidate generation
- [x] Item co-occurrence ("bought together") candidates
- [x] Segment-level trending candidates (age band, channel)
- [x] Item similarity candidates from article attributes (TF-IDF on descriptions)
- [x] Image embedding candidates (pretrained CLIP features, FAISS index)
- [x] Candidate merging and recall-at-candidates report

## Ranking
- [x] Feature builder: user, item and user-item features
- [x] LightGBM LambdaRank training pipeline
- [x] Feature importance and SHAP analysis
- [x] Hyperparameter search with Optuna

## Sequential model
- [x] SASRec-style transformer on user interaction sequences (PyTorch)
- [x] Add transformer as a candidate source; compare with classic pipeline

## Cold start
- [x] Recommend from a single reference image (no history)
- [ ] Blend strategy as a user accumulates interactions

## Serving and write-up
- [ ] FastAPI endpoint: /recommend/{user_id} and /recommend/from-image
- [ ] Results table and plots in README
- [ ] Dockerfile and CI (GitHub Actions running tests)

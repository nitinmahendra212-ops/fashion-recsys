# Roadmap

## Data
- [x] Data loading module for transactions, articles and customers (with dtype optimisation)
- [x] Small synthetic sample dataset generator for tests
- [x] Time-based train/validation split utility
- [x] Evaluation metrics: MAP@12, Recall@12, NDCG@12 with tests

## Baselines
- [ ] Popularity baseline (global and recent-weeks)
- [ ] Repurchase baseline (user's own recent items)
- [ ] Evaluation script that runs any recommender against the validation week

## Candidate generation
- [ ] Item co-occurrence ("bought together") candidates
- [ ] Segment-level trending candidates (age band, channel)
- [ ] Item similarity candidates from article attributes (TF-IDF on descriptions)
- [ ] Image embedding candidates (pretrained CLIP features, FAISS index)
- [ ] Candidate merging and recall-at-candidates report

## Ranking
- [ ] Feature builder: user, item and user-item features
- [ ] LightGBM LambdaRank training pipeline
- [ ] Feature importance and SHAP analysis
- [ ] Hyperparameter search with Optuna

## Sequential model
- [ ] SASRec-style transformer on user interaction sequences (PyTorch)
- [ ] Add transformer as a candidate source; compare with classic pipeline

## Cold start
- [ ] Recommend from a single reference image (no history)
- [ ] Blend strategy as a user accumulates interactions

## Serving and write-up
- [ ] FastAPI endpoint: /recommend/{user_id} and /recommend/from-image
- [ ] Results table and plots in README
- [ ] Dockerfile and CI (GitHub Actions running tests)

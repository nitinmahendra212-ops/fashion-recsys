import numpy as np
import pandas as pd
import pytest
import torch

from recsys.candidates import CANDIDATE_COLUMNS
from recsys.candidates.merge import merge_candidates
from recsys.sequential import (
    PAD,
    ItemVocab,
    SASRec,
    SASRecCandidates,
    SASRecConfig,
    build_sequences,
    pad_left,
    sampled_softmax_loss,
    training_pairs,
)
from recsys.split import time_split

TINY = SASRecConfig(max_len=8, dim=16, heads=2, layers=1, dropout=0.0, epochs=1, batch_size=32, negatives=16, min_item_count=1)


def _tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def _cycle_tx(n_users=120, n_items=12, length=6, seed=0):
    """Every customer walks the cycle 100 -> 101 -> ... -> 100 + n_items - 1 -> 100 from a random start."""
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2020-08-01")
    rows = []
    for u in range(n_users):
        first = int(rng.integers(n_items))
        for step in range(length):
            rows.append((start_date + pd.Timedelta(days=3 * step + int(rng.integers(3))), u, 100 + (first + step) % n_items))
    return _tx(rows)


def test_vocab_round_trip_and_unknown_items():
    vocab = ItemVocab([30, 10, 20, 10])
    assert len(vocab) == 3
    assert vocab.encode([10, 30, 99]).tolist() == [1, 3, PAD]
    assert vocab.decode(np.array([2, 1])).tolist() == [20, 10]
    with pytest.raises(ValueError):
        vocab.decode(np.array([0]))


def test_vocab_min_count():
    tx = _tx([("2020-09-01", 1, 5), ("2020-09-02", 2, 5), ("2020-09-02", 2, 7)])
    assert ItemVocab.from_transactions(tx, min_count=2).article_ids.tolist() == [5]


def test_build_sequences_orders_by_date_and_truncates():
    tx = _tx([("2020-09-03", 1, 30), ("2020-09-01", 1, 10), ("2020-09-02", 1, 20), ("2020-09-01", 2, 99)])
    vocab = ItemVocab([10, 20, 30])
    seqs = build_sequences(tx, vocab, max_len=2)
    assert vocab.decode(seqs[1]).tolist() == [20, 30]
    assert 2 not in seqs  # only an unknown article


def test_pad_left_and_training_pairs():
    assert pad_left([np.array([1, 2]), np.array([3, 4, 5, 6])], 3).tolist() == [[0, 1, 2], [4, 5, 6]]
    inputs, targets = training_pairs({1: np.array([1, 2, 3]), 2: np.array([4])}, max_len=4)
    assert inputs.tolist() == [[0, 0, 1, 2]]
    assert targets.tolist() == [[0, 0, 2, 3]]


def test_forward_is_causal_and_handles_padding():
    torch.manual_seed(0)
    model = SASRec(10, TINY).eval()
    seq = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 3], [0, 0, 0, 1, 2, 3, 4, 5]])
    out = model(seq)
    assert torch.isfinite(out).all()
    assert out[0, :7].abs().sum() == 0  # padded positions are zeroed
    changed = seq.clone()
    changed[1, -1] = 9
    out2 = model(changed)
    assert torch.allclose(out[1, :-1], out2[1, :-1], atol=1e-6)
    assert not torch.allclose(out[1, -1], out2[1, -1])


def test_sampled_softmax_ignores_padding_and_target_collisions():
    torch.manual_seed(0)
    emb = torch.randn(6, 4)
    hidden = torch.randn(1, 3, 4)
    targets = torch.tensor([[0, 2, 3]])
    negatives = torch.tensor([2, 4, 5])
    loss = sampled_softmax_loss(hidden, targets, emb, negatives)
    h = hidden[0, 1:]
    manual = []
    for row, t in zip(h, [2, 3], strict=True):
        logits = torch.cat([(row * emb[t]).sum().view(1), torch.stack([row @ emb[n] for n in [2, 4, 5] if n != t])])
        manual.append(-torch.log_softmax(logits, 0)[0])
    assert torch.isclose(loss, torch.stack(manual).mean(), atol=1e-5)


def test_learns_a_deterministic_cycle():
    tx = _cycle_tx()
    config = SASRecConfig(max_len=8, dim=32, heads=2, layers=1, dropout=0.0, epochs=40, batch_size=64, negatives=11, lr=5e-3, min_item_count=1)
    src = SASRecCandidates(config=config, train_days=None, pool_days=60).fit(tx)
    assert src.loss_history[-1] < src.loss_history[0] * 0.5
    recs = src.recommend(range(120), k=1)
    seqs = tx.sort_values(["customer_id", "t_dat"]).groupby("customer_id")["article_id"].last()
    expected = {u: 100 + (a - 100 + 1) % 12 for u, a in seqs.items()}
    hit = np.mean([recs[u][0] == expected[u] for u in expected])
    assert hit > 0.9


def test_generate_matches_candidate_schema_and_pool(sample):
    split = time_split(sample.transactions)
    src = SASRecCandidates(config=TINY, pool_days=7).fit(split.train)
    users = list(split.ground_truth())
    cands = src.generate(users, n=10)
    assert list(cands.columns) == CANDIDATE_COLUMNS
    assert (cands["source"] == "sasrec").all()
    assert cands.groupby("customer_id").size().max() <= 10
    assert cands.groupby("customer_id")["rank"].min().eq(1).all()
    last = split.train["t_dat"].max().normalize()
    pool = set(split.train.loc[split.train["t_dat"] >= last - pd.Timedelta(days=6), "article_id"])
    assert set(cands["article_id"]) <= pool
    assert not merge_candidates([cands]).empty


def test_customers_without_history_get_nothing(sample):
    src = SASRecCandidates(config=TINY).fit(sample.transactions)
    assert src.generate([-1, -2], n=5).empty
    assert src.recommend([-1]) == {}


def test_refit_false_trains_once(sample):
    src = SASRecCandidates(config=TINY, refit=False)
    src.fit(time_split(sample.transactions, shift_weeks=1).train)
    model = src.model
    src.fit(sample.transactions)
    assert src.model is model
    assert SASRecCandidates(config=TINY).summary()["items"] == 0


def test_save_writes_checkpoint(sample, tmp_path):
    src = SASRecCandidates(config=TINY).fit(sample.transactions)
    ckpt = torch.load(src.save(tmp_path / "sasrec.pt"), weights_only=False)
    assert len(ckpt["article_ids"]) == len(src.vocab)
    assert ckpt["config"]["dim"] == TINY.dim

"""SASRec-style next-item model on purchase sequences (Kang & McAuley, 2018).

Each customer's purchases, ordered by date, form a sequence of article indices.
A small causal transformer reads the sequence and its output at every position
is trained to score the article bought next. At inference the output at the
last position is the customer's "next purchase" vector, scored by dot product
against the item embedding table (shared between input and output).

Training uses sampled softmax: for each position the target competes against a
batch-wide set of uniformly sampled negatives instead of the full catalogue.
With ~40k active articles a full softmax over every position in a batch does
not fit in laptop memory, and sampled softmax gives a much stronger signal than
the single-negative binary loss in the original paper.

Torch is imported here only; the rest of the package does not depend on it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys.baselines import Recommendations
from recsys.candidates import finalize

PAD = 0


@dataclass
class SASRecConfig:
    """Model and training settings for SASRec."""

    max_len: int = 50
    dim: int = 64
    heads: int = 2
    layers: int = 2
    dropout: float = 0.2
    epochs: int = 5
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    negatives: int = 512
    min_item_count: int = 2
    seed: int = 0


class ItemVocab:
    """Article id <-> contiguous index, with 0 reserved for padding."""

    def __init__(self, article_ids: Iterable[int]) -> None:
        self.article_ids = np.asarray(sorted({int(a) for a in article_ids}), dtype=np.int64)
        self._index = pd.Series(np.arange(1, len(self.article_ids) + 1), index=self.article_ids)

    @classmethod
    def from_transactions(cls, transactions: pd.DataFrame, min_count: int = 1) -> ItemVocab:
        counts = transactions["article_id"].value_counts()
        return cls(counts.index[counts >= min_count])

    def __len__(self) -> int:
        return len(self.article_ids)

    def encode(self, article_ids: Iterable[int] | pd.Series) -> np.ndarray:
        """Indices for ``article_ids``; unknown articles map to 0."""
        ids = pd.Series(np.asarray(list(article_ids) if not isinstance(article_ids, pd.Series) else article_ids))
        return self._index.reindex(ids.to_numpy()).fillna(PAD).to_numpy(dtype=np.int64)

    def decode(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if (indices < 1).any() or (indices > len(self)).any():
            raise ValueError("index out of range")
        return self.article_ids[indices - 1]


def build_sequences(transactions: pd.DataFrame, vocab: ItemVocab, max_len: int) -> dict[int, np.ndarray]:
    """Each customer's last ``max_len`` known purchases as vocab indices, oldest first.

    Rows keep their file order within a day, which is how the transactions are
    logged. Articles outside the vocabulary are dropped.
    """
    if transactions.empty:
        return {}
    tx = transactions[["t_dat", "customer_id", "article_id"]].copy()
    tx["idx"] = vocab.encode(tx["article_id"])
    tx = tx[tx["idx"] != PAD]
    tx = tx.sort_values(["customer_id", "t_dat"], kind="stable")
    tx = tx.groupby("customer_id", sort=False).tail(max_len)
    return {int(c): g.to_numpy() for c, g in tx.groupby("customer_id", sort=False)["idx"]}


def pad_left(seqs: Iterable[np.ndarray], max_len: int) -> np.ndarray:
    """Stack sequences into a ``(n, max_len)`` array, keeping the last items and left-padding with 0."""
    seqs = list(seqs)
    out = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-max_len:]
        if len(s):
            out[i, -len(s):] = s
    return out


class SASRec(nn.Module):
    """Causal transformer over item sequences; item embeddings are shared with the output layer."""

    def __init__(self, n_items: int, config: SASRecConfig) -> None:
        super().__init__()
        self.config = config
        self.item_emb = nn.Embedding(n_items + 1, config.dim, padding_idx=PAD)
        self.pos_emb = nn.Embedding(config.max_len, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerEncoderLayer(
            config.dim, config.heads, dim_feedforward=config.dim * 2, dropout=config.dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.dim)
        nn.init.normal_(self.item_emb.weight, std=config.dim**-0.5)
        with torch.no_grad():
            self.item_emb.weight[PAD].zero_()

    def _attention_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """Causal mask that also hides padding keys; every query can still see itself.

        Keeping the diagonal open for padded positions avoids rows where every
        key is masked, which would make the softmax return NaN.
        """
        b, length = seq.shape
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=seq.device), diagonal=1)
        pad_keys = (seq == PAD).unsqueeze(1).expand(b, length, length)
        eye = torch.eye(length, dtype=torch.bool, device=seq.device)
        mask = causal | (pad_keys & ~eye)
        return mask.repeat_interleave(self.config.heads, dim=0)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Hidden state per position, shape ``(batch, length, dim)``; zero at padding."""
        length = seq.shape[1]
        pos = torch.arange(length, device=seq.device)
        x = self.item_emb(seq) * math.sqrt(self.config.dim) + self.pos_emb(pos)
        keep = (seq != PAD).unsqueeze(-1)
        x = self.dropout(x) * keep
        h = self.encoder(x, mask=self._attention_mask(seq))
        return self.norm(h) * keep

    def user_vectors(self, seq: torch.Tensor) -> torch.Tensor:
        """Output at the last position of left-padded sequences."""
        return self.forward(seq)[:, -1]


def sampled_softmax_loss(
    hidden: torch.Tensor, targets: torch.Tensor, item_emb: torch.Tensor, negatives: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy of each target against shared negatives, ignoring padded positions."""
    valid = targets != PAD
    h = hidden[valid]
    t = targets[valid]
    pos = (h * item_emb[t]).sum(-1, keepdim=True)
    neg = h @ item_emb[negatives].T
    neg = neg.masked_fill(negatives.unsqueeze(0) == t.unsqueeze(1), float("-inf"))
    logits = torch.cat([pos, neg], dim=1)
    return nn.functional.cross_entropy(logits, torch.zeros(len(t), dtype=torch.long, device=h.device))


def training_pairs(sequences: dict[int, np.ndarray], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and next-item targets for customers with at least two purchases."""
    usable = [s[-(max_len + 1):] for s in sequences.values() if len(s) >= 2]
    inputs = pad_left((s[:-1] for s in usable), max_len)
    targets = pad_left((s[1:] for s in usable), max_len)
    return inputs, targets


def resolve_device(device: str) -> torch.device:
    """Map ``auto`` to cuda, then mps, then cpu; other values pass through."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def train_sasrec(
    inputs: np.ndarray,
    targets: np.ndarray,
    n_items: int,
    config: SASRecConfig,
    device: str = "cpu",
    log_every: int = 0,
) -> tuple[SASRec, list[float]]:
    """Train on padded input/target arrays; returns the model and mean loss per epoch."""
    torch.manual_seed(config.seed)
    dev = resolve_device(device)
    model = SASRec(n_items, config).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    x_all = torch.from_numpy(inputs)
    y_all = torch.from_numpy(targets)
    gen = torch.Generator().manual_seed(config.seed)
    n_neg = min(config.negatives, n_items)
    history: list[float] = []
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(x_all), generator=gen)
        total, batches = 0.0, 0
        for start in range(0, len(order), config.batch_size):
            idx = order[start : start + config.batch_size]
            x, y = x_all[idx].to(dev), y_all[idx].to(dev)
            negatives = torch.randint(1, n_items + 1, (n_neg,), generator=gen).to(dev)
            loss = sampled_softmax_loss(model(x), y, model.item_emb.weight, negatives)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            batches += 1
            if log_every and batches % log_every == 0:
                print(f"epoch {epoch + 1} batch {batches} loss {total / batches:.4f}", flush=True)
        history.append(total / max(batches, 1))
        if log_every:
            print(f"epoch {epoch + 1}: loss {history[-1]:.4f}", flush=True)
    model.eval()
    return model, history


@dataclass
class SASRecCandidates:
    """Candidate source (and standalone recommender) backed by a SASRec model.

    ``fit`` trains on the last ``train_days`` of the history it is given. With
    ``refit=False`` only the first call trains; later calls just refresh the
    customers' sequences and the item pool. That is how the ranker pipeline
    uses it: the model is trained once on history before the earliest training
    week, so no week sees a model trained on its own labels, and the weekly
    feature build stays cheap.
    """

    config: SASRecConfig = field(default_factory=SASRecConfig)
    train_days: int | None = 180
    pool_days: int = 28
    refit: bool = True
    device: str = "cpu"
    log_every: int = 0
    name: str = "sasrec"

    def __post_init__(self) -> None:
        self.model: SASRec | None = None
        self.vocab: ItemVocab | None = None
        self.loss_history: list[float] = []
        self.train_seconds = 0.0
        self._seqs: dict[int, np.ndarray] = {}
        self._pool = np.zeros(0, dtype=np.int64)

    def fit(self, transactions: pd.DataFrame) -> SASRecCandidates:
        if self.model is None or self.refit:
            self._train(transactions)
        assert self.vocab is not None
        last = transactions["t_dat"].max().normalize()
        recent = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.pool_days - 1)]
        pool = self.vocab.encode(recent["article_id"].unique())
        self._pool = np.sort(pool[pool != PAD])
        self._seqs = build_sequences(transactions, self.vocab, self.config.max_len)
        return self

    def _train(self, transactions: pd.DataFrame) -> None:
        t0 = time.perf_counter()
        window = transactions
        if self.train_days is not None and not transactions.empty:
            last = transactions["t_dat"].max().normalize()
            window = transactions[transactions["t_dat"] >= last - pd.Timedelta(days=self.train_days - 1)]
        self.vocab = ItemVocab.from_transactions(window, self.config.min_item_count)
        if len(self.vocab) == 0:
            raise ValueError("no items left after min_item_count filtering")
        inputs, targets = training_pairs(build_sequences(window, self.vocab, self.config.max_len + 1), self.config.max_len)
        self.model, self.loss_history = train_sasrec(
            inputs, targets, len(self.vocab), self.config, self.device, self.log_every
        )
        self.train_seconds = time.perf_counter() - t0

    @torch.no_grad()
    def scores(self, customer_ids: Iterable[int], batch_size: int = 1024, n: int = 50) -> pd.DataFrame:
        """Top-``n`` pool articles per customer with their dot-product scores."""
        if self.model is None or self.vocab is None:
            raise RuntimeError("call fit first")
        users = [int(c) for c in customer_ids if int(c) in self._seqs]
        if not users or len(self._pool) == 0:
            return pd.DataFrame(columns=["customer_id", "article_id", "score"])
        dev = next(self.model.parameters()).device
        pool = torch.from_numpy(self._pool).to(dev)
        pool_emb = self.model.item_emb.weight[pool]
        k = min(n, len(self._pool))
        parts = []
        for start in range(0, len(users), batch_size):
            chunk = users[start : start + batch_size]
            seq = torch.from_numpy(pad_left((self._seqs[u] for u in chunk), self.config.max_len)).to(dev)
            top = (self.model.user_vectors(seq) @ pool_emb.T).topk(k, dim=1)
            parts.append(
                pd.DataFrame(
                    {
                        "customer_id": np.repeat(np.asarray(chunk, dtype=np.int64), k),
                        "article_id": self.vocab.decode(self._pool[top.indices.cpu().numpy().ravel()]),
                        "score": top.values.cpu().numpy().ravel(),
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)

    def generate(self, customer_ids: Iterable[int], n: int = 50) -> pd.DataFrame:
        return finalize(self.scores(customer_ids, n=n), self.name, n)

    def recommend(self, customer_ids: Iterable[int], k: int = 12) -> Recommendations:
        out = self.scores(customer_ids, n=k)
        return {int(c): g.astype(int).tolist() for c, g in out.groupby("customer_id", sort=False)["article_id"]}

    def save(self, path: Path | str) -> Path:
        if self.model is None or self.vocab is None:
            raise RuntimeError("call fit first")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": asdict(self.config), "article_ids": self.vocab.article_ids, "state": self.model.state_dict()},
            out,
        )
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "train_days": self.train_days,
            "items": len(self.vocab) if self.vocab is not None else 0,
            "loss_per_epoch": [round(x, 4) for x in self.loss_history],
            "train_seconds": round(self.train_seconds, 1),
        }

"""Time-based train/validation splits.

The Kaggle test period is the week after the last transaction date, so the
validation week mirrors that: the final ``val_days`` of the history are held out
and everything before is used for training. ``shift_weeks`` moves the window back
to create extra folds, e.g. for building ranker training data.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class TimeSplit:
    """Train/validation split by date with the validation week's ground truth."""

    train: pd.DataFrame
    valid: pd.DataFrame
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp

    def ground_truth(self) -> dict[int, list[int]]:
        return ground_truth(self.valid)


def time_split(
    transactions: pd.DataFrame,
    val_days: int = 7,
    shift_weeks: int = 0,
    train_days: int | None = None,
) -> TimeSplit:
    """Split by date: ``valid`` is the last ``val_days`` days (after shifting).

    ``train_days`` limits the training window to the most recent days before
    the validation period; ``None`` keeps the full history. Days are whole
    calendar days, so timestamps with a time of day on ``valid_end`` still
    count as validation.
    """
    if val_days <= 0:
        raise ValueError("val_days must be positive")
    if shift_weeks < 0:
        raise ValueError("shift_weeks must be non-negative")
    if train_days is not None and train_days <= 0:
        raise ValueError("train_days must be positive or None")
    if transactions.empty:
        raise ValueError("cannot split an empty transactions frame")

    last = transactions["t_dat"].max().normalize()
    valid_end = last - pd.Timedelta(weeks=shift_weeks)
    valid_start = valid_end - pd.Timedelta(days=val_days - 1)

    t = transactions["t_dat"]
    valid = transactions[(t >= valid_start) & (t < valid_end + pd.Timedelta(days=1))]
    train_mask = t < valid_start
    if train_days is not None:
        train_mask &= t >= valid_start - pd.Timedelta(days=train_days)
    train = transactions[train_mask]
    return TimeSplit(train=train, valid=valid, valid_start=valid_start, valid_end=valid_end)


def ground_truth(valid: pd.DataFrame) -> dict[int, list[int]]:
    """Distinct articles bought per customer, in first-purchase order."""
    dedup = valid.drop_duplicates(["customer_id", "article_id"])
    return {int(k): v.tolist() for k, v in dedup.groupby("customer_id", sort=False)["article_id"]}

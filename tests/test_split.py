import pandas as pd
import pytest

from recsys.split import ground_truth, time_split


def test_validation_week_is_last_seven_days(sample):
    s = time_split(sample.transactions)
    last = sample.transactions["t_dat"].max()
    assert s.valid_end == last
    assert s.valid["t_dat"].min() >= last - pd.Timedelta(days=6)
    assert s.train["t_dat"].max() < s.valid_start
    assert len(s.train) + len(s.valid) == len(sample.transactions)


def test_shift_and_train_window(sample):
    s = time_split(sample.transactions, shift_weeks=1, train_days=14)
    last = sample.transactions["t_dat"].max()
    assert s.valid_end == last - pd.Timedelta(weeks=1)
    assert s.valid["t_dat"].max() <= s.valid_end
    assert s.train["t_dat"].min() >= s.valid_start - pd.Timedelta(days=14)


def test_invalid_val_days(sample):
    with pytest.raises(ValueError):
        time_split(sample.transactions, val_days=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"shift_weeks": -1}, {"train_days": 0}, {"train_days": -7}],
)
def test_invalid_window_arguments(sample, kwargs):
    with pytest.raises(ValueError):
        time_split(sample.transactions, **kwargs)


def test_empty_transactions_raise(sample):
    with pytest.raises(ValueError, match="empty"):
        time_split(sample.transactions.iloc[:0])


def test_time_of_day_on_last_day_is_validation():
    tx = pd.DataFrame(
        {
            "t_dat": pd.to_datetime(
                ["2020-09-01 10:00", "2020-09-20 09:30", "2020-09-22 00:00", "2020-09-22 18:45"]
            ),
            "customer_id": [1, 2, 3, 4],
            "article_id": [10, 11, 12, 13],
        }
    )
    s = time_split(tx)
    assert s.valid_end == pd.Timestamp("2020-09-22")
    assert sorted(s.valid["customer_id"]) == [2, 3, 4]
    assert s.train["customer_id"].tolist() == [1]
    assert len(s.train) + len(s.valid) == len(tx)


def test_ground_truth_dedups_and_keeps_order():
    valid = pd.DataFrame({"customer_id": [1, 1, 2, 1], "article_id": [10, 11, 10, 10]})
    assert ground_truth(valid) == {1: [10, 11], 2: [10]}

import pytest

from recsys.data import Dataset
from recsys.synthetic import make_sample_dataset


@pytest.fixture(scope="session")
def sample() -> Dataset:
    return make_sample_dataset(n_users=200, n_items=120, n_days=42, seed=1)

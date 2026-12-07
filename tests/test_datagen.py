"""Check the seeded benchmark data in benchmarks/datagen.py. Runs on the CPU, no GPU needed."""
import numpy as np
import pytest

from benchmarks.datagen import VALUE_RANGE, group_keys, uniform_int32

INT_MIN = -2**31  # the group-by table marks empty slots with INT_MIN, so no key may equal it


def test_same_seed_gives_same_values():
    assert np.array_equal(uniform_int32(1000), uniform_int32(1000))
    assert not np.array_equal(uniform_int32(1000), uniform_int32(1000, seed=1))


def test_uniform_values_stay_in_range():
    x = uniform_int32(10_000)
    assert x.dtype == np.int32
    assert x.min() >= 0 and x.max() < VALUE_RANGE


@pytest.mark.parametrize("dist", ["uniform", "zipf"])
def test_group_keys_never_int_min_and_stay_within_groups(dist):
    keys = group_keys(50_000, groups=100, dist=dist)
    assert keys.dtype == np.int32
    assert (keys != INT_MIN).all()
    assert len(np.unique(keys)) <= 100

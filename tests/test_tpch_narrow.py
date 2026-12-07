"""Check the Q1 column encoding in benchmarks/tpch_data.py. Runs on the CPU, no GPU needed."""
import numpy as np
import pytest

from benchmarks import tpch_data

# The types narrow() must return: 10 bytes per row instead of 19.
NARROW_TYPES = {"price": np.int32, "qty": np.uint8, "disc": np.uint8, "tax": np.uint8,
                "ship": np.uint16, "gid": np.uint8}


def wide_table():
    return {"price": np.array([100, 200], np.int64), "qty": np.array([100, 200], np.int16),
            "disc": np.array([5, 6], np.int16), "tax": np.array([1, 2], np.int16),
            "ship": np.array([tpch_data.SHIP_BASE, tpch_data.SHIP_BASE + 9], np.int32),
            "gid": np.array([0, 5], np.uint8)}


@pytest.mark.parametrize("col, value", [("price", 2**31), ("qty", 25_600), ("disc", 300),
                                        ("ship", tpch_data.SHIP_BASE - 1),
                                        ("ship", tpch_data.SHIP_BASE + 65536)])
def test_narrow_raises_out_of_range(col, value):
    wide = wide_table()
    wide[col] = wide[col].astype(np.int64)
    wide[col][1] = value
    with pytest.raises(ValueError):
        tpch_data.narrow(wide)


def test_narrow_rejects_qty_with_a_fraction():
    wide = wide_table()
    wide["qty"] = np.array([150, 200], np.int16)  # 1.50 units cannot be stored as whole units
    with pytest.raises(ValueError, match="fraction"):
        tpch_data.narrow(wide)


def test_narrow_keeps_values():
    wide = {"price": np.array([90_091, 10_494_950], np.int64),
            "qty": np.array([100, 5000], np.int16), "disc": np.array([0, 10], np.int16),
            "tax": np.array([0, 8], np.int16),
            "ship": np.array([tpch_data.SHIP_BASE, tpch_data.SHIP_BASE + 2525], np.int32),
            "gid": np.array([0, 5], np.uint8)}
    n = tpch_data.narrow(wide)
    assert {k: v.dtype for k, v in n.items()} == {k: np.dtype(t) for k, t in NARROW_TYPES.items()}
    assert n["qty"].tolist() == [1, 50] and n["ship"].tolist() == [0, 2525]
    assert n["price"].tolist() == [90_091, 10_494_950]

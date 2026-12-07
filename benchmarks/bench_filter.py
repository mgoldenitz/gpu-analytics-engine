"""Time `value < threshold` on CPU and GPU engines; write benchmarks/results/filter.csv.

Run from the project root:  python -m benchmarks.bench_filter
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import cupy as cp
import duckdb
import numpy as np
import pandas as pd
import polars as pl

from benchmarks.datagen import SIZES, thresholds, uniform_int32
from benchmarks.summary import print_summary
from engine.filter import filter_less_than

WARMUP, RUNS = 3, 10
GPU_BYTES = 8 * 1024**3
OUT = Path(__file__).parent / "results" / "filter.csv"

# GPU engines: (device array, threshold) -> device array of the passing values.
# bytes_per_row is a high estimate of peak GPU memory per input row, for the 8 GB check.
GPU_ENGINES = {
    "cupy_builtin": (lambda xd, t: xd[xd < t], 24),  # x, bool mask, int64 indices, out
    "filter_cub": (lambda xd, t: filter_less_than(xd, t, scan="cub"), 24),  # x, flags, cumsum, pos, out
    "filter_own": (lambda xd, t: filter_less_than(xd, t, scan="own"), 20),  # x, flags, pos, out
}


def warm_gpu(fn, seconds=1.0):
    """Run fn in a busy loop. After about 20 s idle (long CPU runs) the GPU sits in P8
    (SM 180 MHz, memory 405 MHz) and 3 warmups do not always lift it; about 0.15 s does."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        fn()
        cp.cuda.Device().synchronize()


def gpu_ms(fn):
    """median_ms for a GPU mode: full clocks first."""
    warm_gpu(fn)
    return median_ms(fn)


def median_ms(fn):
    """3 warmup runs, then the median of 10. The GPU is synchronized around each run."""
    dev = cp.cuda.Device()
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        dev.synchronize()
        t0 = time.perf_counter()
        fn()
        dev.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def cpu_engines(x):
    """Each engine gets its frame or table once; only the filter is timed."""
    s = pd.Series(x, copy=False)
    df = pl.DataFrame({"v": x})
    con = duckdb.connect()
    con.register("t", {"v": x})  # DuckDB scans the numpy array in place
    return {
        "pandas": lambda t: s[s < t].to_numpy(),
        "polars": lambda t: df.filter(pl.col("v") < t)["v"].to_numpy(),
        "duckdb": lambda t: con.execute("SELECT v FROM t WHERE v < ?", [t]).fetchnumpy()["v"],
    }


def pinned_empty(n, dtype=np.int32):
    """A numpy array in page-locked host memory (the array keeps the buffer alive)."""
    dtype = np.dtype(dtype)
    return np.frombuffer(cp.cuda.alloc_pinned_memory(max(n, 1) * dtype.itemsize), dtype, n)


def to_host_pinned(d, out_pin):
    """Copy device array d into the front of the pinned buffer; return that view."""
    view = out_pin[:d.size]
    d.get(out=view)
    return view


def check(engine, got, expected):
    if not np.array_equal(got, expected):
        raise AssertionError(f"{engine} result differs from pandas")


def bench_size(n, rows, skipped):
    x = uniform_int32(n)
    ts = thresholds(x)
    cpu = cpu_engines(x)
    xd = cp.asarray(x)
    x_pin = pinned_empty(n)  # input already in pinned memory, as a pinned data loader would give it
    x_pin[:] = x
    out_pin = pinned_empty(n)  # large enough for any selectivity
    for pct, t in ts.items():
        expected = cpu["pandas"](t)
        for name, f in cpu.items():
            check(name, f(t), expected)
            rows.append((name, n, pct, "cpu", median_ms(lambda: f(t))))
        for name, (f, bytes_per_row) in GPU_ENGINES.items():
            if n * bytes_per_row > GPU_BYTES:
                skipped.append(f"{name} n={n:,}: needs about {n * bytes_per_row / 1e9:.1f} GB")
                continue
            check(name, cp.asnumpy(f(xd, t)), expected)
            check(name + " pinned", to_host_pinned(f(cp.asarray(x_pin), t), out_pin), expected)
            # The lambdas run inside this loop; the del below comes after it. Pyflakes cannot see that.
            rows.append((name, n, pct, "kernel_only", gpu_ms(lambda: f(xd, t))))  # noqa: F821
            rows.append((name, n, pct, "e2e_pageable",
                         gpu_ms(lambda: cp.asnumpy(f(cp.asarray(x), t)))))
            rows.append((name, n, pct, "e2e_pinned",
                         gpu_ms(lambda: to_host_pinned(f(cp.asarray(x_pin), t), out_pin))))  # noqa: F821
        print(f"n={n:,} sel={pct}% done", flush=True)
    del xd, x_pin, out_pin
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def main():
    rows, skipped = [], []
    for n in SIZES:
        bench_size(n, rows, skipped)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["engine", "n", "selectivity_pct", "mode", "median_ms"])
        w.writerows((e, n, p, m, f"{ms:.3f}") for e, n, p, m, ms in rows)
    for s in skipped:
        print("skipped:", s)
    print_summary(out)


if __name__ == "__main__":
    main()

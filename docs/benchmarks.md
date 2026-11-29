# Benchmarks

The full benchmark method and the filter and group-by results behind the summary in the [README](../README.md). All numbers are median times in milliseconds from `benchmarks/results/filter.csv` and `groupby.csv`. "Pinned" and "pageable" times include the copy to the GPU and back. "Kernel only" times start and end with the data already on the GPU. GPU filter numbers use my own scan (scan="own") unless stated. The charts are in the README.

## The GPU clock lock

All GPU times in the CSVs and charts were measured with the SM clock locked at 945 MHz and the memory clock at 12001 MHz (`nvidia-smi -lgc 945,945` and `nvidia-smi -lmc 12001,12001`, as administrator).

- Reason: at stock clocks, the laptop GPU changed its clock from run to run (power states P8 and P4), and some group-by times changed by 60 to 77% between runs. With the lock, the times are repeatable.
- Cost: the locked times are slower than at stock clocks. For example, the block group-by kernel at 10 groups takes 27.0 ms locked and 12.4 ms at stock clocks. Thus, compare the GPU numbers with each other and with the CPU engines on this machine, not with other GPU benchmarks.
- Check: nvidia-smi logged the clocks every 100 ms during each timing run. A sample counted as on the lock at 937, 945 or 952 MHz (the supported steps nearest 945) and 12001 MHz memory. The first 1.0 s of each window is skipped (the warmup moves the card from P4 to P0). Results: a soak of 1,090 samples with 0 off the lock; group-by 144 windows with 0 off (32 windows were shorter than 1 s and had no samples); Q1 (`q1_v1`, `q1_v2` and `q1_v3`, rerun for v1.2.0) 12 windows with 0 off (3 windows had no samples after the skip); filter 13 cells off, of which 10 were run again on the lock. 3 filter cells stay off the lock (see [known-issues.md](known-issues.md)).
- The CPU engines do not depend on the GPU clock.
- To remove the lock: `nvidia-smi -rgc` and `nvidia-smi -rmc` (as administrator).

## Filter: Polars wins end to end from 10M rows

The query is `value < threshold` on one int32 column, with 10% of the rows passing. The GPU filter (pinned) beats pandas and DuckDB at every size from 1M to 200M rows. Against Polars, it wins only at 1M rows: 0.533 ms against 0.848 ms (pageable: 0.681 ms). From 10M rows Polars wins: 2.2 ms against 4.2 ms at 10M, 15.5 ms against 42.6 ms at 100M, and 29.8 ms against 75.8 ms at 200M. Thus there is no crossover point against Polars: the GPU wins at the smallest size and loses at every larger size.

## Filter: the copies are most of the GPU time

At 100M rows and 10% selectivity, the GPU kernels take 21.6 ms. End-to-end, the same filter requires 66.0 ms with pageable memory and 42.6 ms with pinned memory. In other words, the copy and transfer overhead is 67% of the pageable time and 49% of the pinned time. The copy part is the end-to-end time minus the kernel-only time, so it also includes the allocation of the output. At the locked clock, Polars (15.5 ms) is faster than my own kernels alone. With CUB's scan the kernels take 13.4 ms, but the pinned time is still 34.2 ms.

The pinned times start with the data already in the pinned buffer. In the stock-clock run (before the lock), the copy from normal memory into the pinned buffer took 21.2 ms at 100M rows. I did not measure it again under the lock.

## Filter at 1% selectivity: Polars wins at every size

At 1% selectivity, Polars beats the GPU (pinned) at every size, also at 1M rows (0.403 ms against 0.479 ms). At 100M rows Polars requires 10.7 ms. The GPU requires 40.2 ms end to end, and the kernels alone take 20.8 ms (12.7 ms with CUB's scan).

## Group-by: GPU against the CPU engines

The query is `SELECT key, SUM(value), COUNT(*) GROUP BY key` on 100M rows with uniform keys. The GPU block strategy (pinned) beats every CPU engine at every group count. Against Polars, it requires 57.4 ms against 87.3 ms at 10 groups, 54.3 ms against 125.9 ms at 1K groups, and 129.2 ms against 1,102.6 ms at 1M groups. With Zipf keys at 1K groups, Polars took 731.4 ms and DuckDB 130.2 ms. I did not measure why Polars is slower there.

## Where the group-by loses: the global strategy at 10 groups

The global strategy loses to Polars and DuckDB at 10 groups: 189.7 ms (pinned) against 87.3 ms and 122.9 ms. Its kernel alone requires 159.4 ms. With 10 groups, all threads do atomic adds on the same few table slots, so the hardware runs these adds one after another. The block strategy adds up the rows of each block in shared memory first, so the kernel time goes down to 27.0 ms.

## Group-by: block against global

These are kernel-only times at 100M rows. The block strategy is 5.90x faster than global at 10 groups with uniform keys and 4.98x faster with Zipf keys. At 1K groups it is 1.60x (uniform) and 1.51x (Zipf) faster. At 1M uniform groups it is about 4% slower (98.0 ms against 94.1 ms). Most of those rows do not find a place in the shared table and go to the global table anyway. At 1M Zipf groups the common keys stay in the shared table, so block is 2.34x faster (33.0 ms against 77.2 ms).

## Method

- Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (sm_120, 8,151 MiB, 55 W), Intel Core 9 270H, 31.7 GB RAM, Windows 11 Home. NVIDIA driver 621.24. SM clock locked at 945 MHz and memory at 12001 MHz (see The GPU clock lock).
- Software: Python 3.14.7, CuPy (cupy-cuda13x) 14.2.0 with CUDA runtime 13.2, NumPy 2.5.5, pandas 3.1.1, Polars 2.2.0, DuckDB 2.0.1, pyarrow 26.0.1. compute-sanitizer is from CUDA toolkit 13.5. These versions were read on 2026-11-26. Exact versions are in `requirements.txt`.
- Filter and group-by data is made in memory with a fixed seed (`benchmarks/datagen.py`). Values are uniform int32 in [0, 1,000,000,000). Filter sizes are 1M, 10M, 50M, 100M and 200M rows, at 1, 10, 50 and 90% selectivity. Group-by sizes are 1M, 10M, 50M and 100M rows, with 10, 1K and 1M groups. Group keys are distinct random values in [0, 2^31 - 1), uniform or Zipf (a = 1.2).
- Q1 data is TPC-H lineitem from DuckDB's `dbgen` at SF1 and SF10, stored outside the repo in `C:\data\gpu-analytics-engine`.
- Each point does 3 warmup runs and then takes the median of 10 runs. The GPU is synchronized before and after each run.
- Each CPU engine gets its frame or table before the timer starts, so only the query is timed. Every engine sums int32 as int64 (Polars with `.cast(pl.Int64)`, DuckDB with `::BIGINT`). Every result is checked before it is timed: against pandas for the filter and group-by, against DuckDB's Q1 answer for Q1.
- GPU modes: `kernel_only` starts and ends with the data on the GPU. `e2e_pageable` copies from and to normal NumPy memory. `e2e_pinned` copies from and to page-locked memory. The pinned input buffer is filled before the timer starts, as a pinned data loader would give it. Q1 has only `kernel_only` and `e2e_pinned`.
- The timed runs leave out the first call. In the stock-clock run (before the lock), in a fresh process with an empty kernel cache, at 100M rows, the first filter call took 169.4 ms (second call 12.3 ms). The first block group-by call took 3.7 s (second call 90.2 ms).
- The crossover point is the smallest row count from which the GPU wins at that size and at all larger sizes.
- All runs used the Windows Best performance power mode on AC. Earlier runs in Balanced mode had the CPU at 800 to 900 MHz and made Polars up to 2x slower. They are in git history.
- Before each run I checked free RAM (stop below 5 GB), the Best performance overlay, AC power, and that no other process used more than 5% CPU. Some gate outputs were not saved (see [known-issues.md](known-issues.md)).
- Known noise:
  - Polars on the filter at 100M rows, 10%, took 23.8 ms in the stock-clock run and 15.5 ms in the locked run (-35%). Polars does not use the GPU, so the lock does not explain it. I did not measure the cause.
  - In the stock-clock run, Polars at 1K uniform groups and 100M rows had two modes (114.2, 137.4 and 544.7 ms in three runs). The locked run gave 125.9 ms.
  - `benchmarks/results/filter_noisy_run1.csv` is an old run with only 3.4 GB RAM free and is not used in the charts.

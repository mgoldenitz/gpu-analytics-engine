# GPU Analytics Engine

New to GPUs or databases? Start with the [plain-language overview](docs/README_SIMPLE.md).

Hand-written CUDA filter, hash group-by and TPC-H Q1 kernels in CuPy RawKernel, benchmarked against pandas, Polars and DuckDB on an RTX 5060 Laptop GPU.

Status: frozen on 2026-11-28, v1.2.0. No new features.

Film: [The copy decides](https://github.com/mgoldenitz/gpu-analytics-engine/releases/download/film-v1/gpu-circuit.mp4) (MP4, 59 MB, CC BY 4.0), a short narrated film about this project.

[![Poster of the film The copy decides](https://github.com/mgoldenitz/gpu-analytics-engine/releases/download/film-v1/poster.jpg)](https://github.com/mgoldenitz/gpu-analytics-engine/releases/download/film-v1/gpu-circuit.mp4)

- TPC-H Q1, SF10 (59,986,052 rows), all engines on the same narrow columns: 27.3 ms on the GPU end to end (pinned, `q1_v3`), against 133.6 ms for Polars and 209.6 ms for DuckDB.
- Group-by, 100M rows, 1M groups: 129.2 ms on the GPU (block strategy, pinned), against 1,102.6 ms for Polars.
- Filter, 100M rows, 10% selectivity: Polars wins. It takes 15.5 ms. The GPU takes 42.6 ms end to end (pinned), and its kernels alone take 21.6 ms.
- Group-by, 100M rows, 10 groups: the block kernel is 5.90x faster than the global kernel (27.0 ms against 159.4 ms).

Every query copies its columns to the GPU first, and that copy decides who wins: the GPU wins only when its kernel saves more time than the copy costs. In the figure, copy time = end to end minus kernel only.

<img src="docs/figures/system_overview.svg" alt="Query path, left to right: pinned host memory, copy to GPU, GPU kernel, copy back, result in host memory; under the kernel, the filter, group-by and Q1 results">

## The GPU clock is locked at 945 MHz

All GPU times in the CSVs and charts were measured with the SM clock locked at 945 MHz and the memory clock at 12001 MHz (`nvidia-smi -lgc 945,945` and `nvidia-smi -lmc 12001,12001`, as administrator). At stock clocks the laptop GPU changed its clock from run to run (power states P8 and P4), and some group-by times changed by 60 to 77% between runs. With the lock the times are repeatable, but slower: the block group-by kernel at 10 groups takes 27.0 ms locked and 12.4 ms at stock clocks. Thus, compare the GPU numbers with each other and with the CPU engines on this machine, not with other GPU benchmarks. The CPU engines do not depend on the GPU clock.

nvidia-smi logged the clocks every 100 ms during each timing run. 3 filter cells stay off the lock (see `docs/known-issues.md`); the per-sweep checks are in [docs/benchmarks.md](docs/benchmarks.md). To remove the lock: `nvidia-smi -rgc` and `nvidia-smi -rmc` (as administrator).

## Results

All numbers are median times in milliseconds from `benchmarks/results/filter.csv`, `groupby.csv` and `tpch_q1.csv`. "Pinned" and "pageable" times include the copy to the GPU and back. "Kernel only" times start and end with the data already on the GPU. GPU filter numbers use my own scan (scan="own") unless stated.

### TPC-H Q1: the GPU wins end to end at SF1 and SF10

![TPC-H Q1 at SF1 and SF10](docs/figures/tpch_q1.png)

Q1 filters lineitem on the ship date, groups by (returnflag, linestatus), and computes 4 sums, 3 averages and a count. The group id has only 6 possible values, so all Q1 kernels keep 36 sums (6 groups x 6 aggregates), indexed directly by group id, with no hash table. There are three kernels, and each one removes the limit that Nsight Compute found in the one before. The full steps are in [docs/q1.md](docs/q1.md).

- `q1_v1` does the filter and the group-by in one fused kernel, with shared atomic adds and one global atomic add per block. At SF10 it takes 66.2 ms with kernel only and 109.1 ms end to end (pinned). It ran 296,781,817 shared atomic instructions and used 4.90% of the peak DRAM bandwidth, so the shared atomics were the limit.
- `q1_v2` keeps each thread's 36 totals in registers and adds them across each warp with `__shfl_down_sync`, so it runs 9,994 shared atomic instructions. At SF10 it takes 11.4 ms with kernel only and 54.3 ms end to end, against 148.3 ms for Polars.
- `q1_v3` reads narrow columns, 10 bytes per row instead of 19, with 4-row vector loads. At SF10 it takes 4.7 ms with kernel only and 27.3 ms end to end. On the same narrow columns, Polars takes 133.6 ms, DuckDB 209.6 ms and pandas 3,556.6 ms, so `q1_v3` is 4.89x faster than Polars. At SF1 it takes 2.9 ms against 16.4 ms (5.68x).

![Q1 kernel steps: v1 shared atomics, v2 register totals, v3 narrow columns](docs/figures/q1_kernel_story.svg)

The copies are still most of the GPU time. At SF10, end to end minus kernel only is 22.7 ms of the 27.3 ms for `q1_v3`. The columns are encoded to integers once, before the timers, for all engines, and the encoding itself is not timed for any engine. Every engine's result is checked against DuckDB's own Q1 answer before it is timed. Threads: pandas 1, Polars 20, DuckDB 20.

### Filter: Polars wins end to end from 10M rows

![Filter crossover at 10% selectivity](docs/figures/filter_crossover.png)

The query is `value < threshold` on one int32 column, with 10% of the rows passing. The GPU filter (pinned) beats pandas and DuckDB at every size from 1M to 200M rows. Against Polars, it wins only at 1M rows: 0.533 ms against 0.848 ms. At 100M rows Polars takes 15.5 ms and the GPU 42.6 ms. At 1% selectivity Polars wins at every size.

![Filter time split at 100M rows](docs/figures/filter_time_split.png)

At 100M rows and 10% selectivity, the GPU kernels take 21.6 ms. Thus the copies are 67% of the pageable time (66.0 ms) and 49% of the pinned time (42.6 ms). With CUB's scan the kernels take 13.4 ms, but the pinned time is still 34.2 ms.

### Group-by: the block strategy beats every CPU engine

![Group-by time by number of groups](docs/figures/groupby_by_groups.png)

The query is `SELECT key, SUM(value), COUNT(*) GROUP BY key` on 100M rows with uniform keys. The GPU block strategy (pinned) beats every CPU engine at every group count. Against Polars, it takes 57.4 ms against 87.3 ms at 10 groups, 54.3 ms against 125.9 ms at 1K groups, and 129.2 ms against 1,102.6 ms at 1M groups. The global strategy loses to Polars and DuckDB at 10 groups (189.7 ms pinned), because all threads do atomic adds on the same few table slots.

![Speedup of block over global](docs/figures/groupby_block_speedup.png)

With kernel only, the block strategy is 5.90x faster than global at 10 uniform groups and 1.60x faster at 1K. At 1M uniform groups it is about 4% slower (98.0 ms against 94.1 ms), because most rows do not find a place in the shared table. The Zipf results and the rest of the filter and group-by detail are in [docs/benchmarks.md](docs/benchmarks.md).

## Profiling

Nsight Systems and Nsight Compute results for the filter, the group-by and all three Q1 kernels are in [docs/profiling.md](docs/profiling.md).

## What is inside

- `engine/filter.py`: flag, scan and scatter, with my own scan (`scan="own"`) or NVIDIA CUB (`scan="cub"`).
- `engine/scan.py`: my own work-efficient (Blelloch) exclusive scan, as in GPU Gems 3, chapter 39.
- `engine/groupby.py`: a hash table with open addressing and linear probing, with the `global` and `block` strategies.
- `engine/q1.py`: the `q1_v1` and `q1_v2` kernels, and the 3 averages on the host.
- `engine/q1_narrow.py`: the `q1_v3` kernel on narrow columns.
- `benchmarks/tpch_data.py`: makes the TPC-H data with DuckDB, encodes the Q1 columns and saves DuckDB's Q1 answer as the reference.

How each kernel works is in [docs/engine.md](docs/engine.md).

## How I tested it

- 200 pytest tests check every kernel against pandas (filter and group-by), NumPy (scan) or DuckDB (Q1), with sizes around the block boundaries.
- `compute-sanitizer --tool memcheck` runs the full suite with the CuPy memory pool off: 0 errors. racecheck and synccheck on the scan, the block group-by and the Q1 tests: 0 hazards and 0 errors.
- racecheck does not find races between shared-memory atomics and plain shared-memory reads, so the pandas tests are the real check for the block kernels.

The full test list is in [docs/engine.md](docs/engine.md).

## Benchmark method

![Benchmark pipeline for filter, group-by and Q1: pre-run checks, GPU clock lock at 945 MHz, input data, CPU and GPU runs, check against pandas (filter, group-by) or the DuckDB answer (Q1), median time, per-window clock check, CSV, charts](docs/figures/benchmark_pipeline.svg)

- Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (sm_120, 8,151 MiB, 55 W), Intel Core 9 270H, 31.7 GB RAM, Windows 11 Home. NVIDIA driver 621.24.
- Software: Python 3.14.7, CuPy (cupy-cuda13x) 14.2.0, pandas 3.1.1, Polars 2.2.0, DuckDB 2.0.1. Exact versions are in `requirements.txt`.
- Each point does 3 warmup runs and then takes the median of 10 runs. The GPU is synchronized before and after each run.
- Each CPU engine gets its frame or table before the timer starts, so only the query is timed. Every engine sums int32 as int64, and every result is checked before it is timed.
- GPU modes: `kernel_only` starts and ends with the data on the GPU. `e2e_pageable` copies from and to normal NumPy memory. `e2e_pinned` copies from and to page-locked memory. Q1 has only `kernel_only` and `e2e_pinned`.
- All runs used the Windows Best performance power mode on AC, with at least 5 GB free RAM and no other process above 5% CPU.

Data sizes, first-call times and known noise are in [docs/benchmarks.md](docs/benchmarks.md).

## Limitations

- Keys and values are int32 only. Other types need new kernels.
- Scan positions are int32, so one call can take at most 2^31 - 1 rows.
- The GPU has 8 GB of memory. The group-by table needs 24 bytes per slot, so about 2^27 groups fit. The group-by raises MemoryError before it allocates a table that is too big. This memory check does not count the inputs or the outputs.
- The caller must give `expected_groups`. A value that is too low raises an error, and a value that is too high wastes memory. The group-by output is in hash order, not key order.
- At 1M uniform groups and 100M rows, an `expected_groups` value 2x too high made the block kernel 1.93x slower. A value 10x too high made it 2.46x slower. This was one run at stock clocks, outside the CSVs.
- Q1: the group ids are fixed to the 6 TPC-H (returnflag, linestatus) pairs, and the largest int64 sum is at 0.737 of 2^63 at SF10. A bigger scale factor needs wider sums. The narrow ship date (uint16 days since 1992-01-02) and int32 price fit TPC-H data at any scale factor, because dbgen keeps the same ranges; `narrow()` raises an error if a value does not fit.
- Copy speed: in Nsight Systems (session 1, stock clocks) the filter copy to the GPU ran at 26.4 GB/s and the group-by copy at 22.2 GB/s. I did not find the cause of this 16% gap.
- Nsight Compute reports the DRAM clock as 8.99 GHz in session 1 (stock clocks) and 11.99 GHz under the lock. The DRAM % of peak uses that clock, so the DRAM % values of the two sessions are not directly comparable.
- The times are at a locked 945 MHz SM clock, which is slower than stock. This is a laptop GPU. A desktop card or a data-center GPU may give different crossover points.
- All results come from one machine. I did not repeat them on other hardware.

## How to run

Run from the project root in PowerShell. You need an NVIDIA GPU and a driver that supports CUDA 13.

```
python -m venv C:\venvs\gpu-analytics-engine
C:\venvs\gpu-analytics-engine\Scripts\Activate.ps1
pip install -r requirements.txt
python check_gpu.py
python -m benchmarks.tpch_data
pytest
python -m benchmarks.bench_filter
python -m benchmarks.bench_groupby
python -m benchmarks.bench_q1
python -m benchmarks.plot
python -m benchmarks.plot_q1
```

- `check_gpu.py` must print the GPU name, the compute capability (for example `sm_120`) and `True` before any other work.
- `benchmarks.tpch_data` makes the TPC-H data at SF0.01, SF1 and SF10 in `C:\data\gpu-analytics-engine`. The Q1 tests need SF0.01 and SF1.
- `pytest tests\test_filter.py::test_filter_matches_pandas` runs one test function (60 cases).
- The benchmarks write `benchmarks/results/filter.csv`, `groupby.csv` and `tpch_q1.csv`. `plot.py` writes the four filter and group-by charts and `plot_q1.py` writes the Q1 chart to `docs/figures/`. The filter and group-by chart titles are fixed text, so check them after a new run.
- To get the same clocks as the CSVs, lock them first as administrator (`nvidia-smi -lgc 945,945` and `nvidia-smi -lmc 12001,12001`), and remove the lock after (`nvidia-smi -rgc` and `nvidia-smi -rmc`).

## References

References and related work. The code in this repo is my own.

- [NVIDIA/cuda-samples, scan sample](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/2_Concepts_and_Techniques/scan)
- [NVIDIA/cccl, CUB device scan (`cub/cub/device/device_scan.cuh`)](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_scan.cuh)
- [NVIDIA/cuCollections, `static_map`](https://github.com/NVIDIA/cuCollections/blob/dev/include/cuco/static_map.cuh), [linear probing (`probing_scheme.cuh`)](https://github.com/NVIDIA/cuCollections/blob/dev/include/cuco/probing_scheme.cuh) and [shared-memory example](https://github.com/NVIDIA/cuCollections/blob/dev/examples/static_set/shared_memory_example.cu)
- [GPU Gems 3, chapter 39: Parallel Prefix Sum (Scan) with CUDA](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) (Harris, Sengupta, Owens)
- [NVIDIA/cudf](https://github.com/NVIDIA/cudf), GPU DataFrame library (RAPIDS)
- [anilshanbhag/crystal](https://github.com/anilshanbhag/crystal), GPU library for SQL queries

## License

MIT. See [LICENSE](LICENSE).


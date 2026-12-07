# Methodology

This page has the method details that the [main README](../README.md) leaves out. The results are in the README. The per-sweep checks and the data sizes are in [benchmarks.md](benchmarks.md).

## The GPU clock is locked at 945 MHz

All GPU times in the CSVs and charts were measured with the SM clock locked at 945 MHz and the memory clock at 12001 MHz (`nvidia-smi -lgc 945,945` and `nvidia-smi -lmc 12001,12001`, as administrator). At stock clocks the laptop GPU changed its clock from run to run (power states P8 and P4), and some group-by times changed by 60 to 77% between runs. With the lock the times are repeatable, but slower: the block group-by kernel at 10 groups takes 27.0 ms locked and 12.4 ms at stock clocks. Thus, compare the GPU numbers with each other and with the CPU engines on this machine, not with other GPU benchmarks. The CPU engines do not depend on the GPU clock.

nvidia-smi logged the clocks every 100 ms during each timing run. Three filter cells stay off the lock (see [known-issues.md](known-issues.md)). To remove the lock, run `nvidia-smi -rgc` and `nvidia-smi -rmc` as administrator.

## Benchmark method

![Benchmark pipeline for filter, group-by and Q1: pre-run checks, GPU clock lock at 945 MHz, input data, CPU and GPU runs, check against pandas (filter, group-by) or the DuckDB answer (Q1), median time, per-window clock check, CSV, charts](figures/benchmark_pipeline.svg)

The hardware is an NVIDIA GeForce RTX 5060 Laptop GPU (sm_120, 8,151 MiB, 55 W), an Intel Core 9 270H, 31.7 GB of RAM and Windows 11 Home. The NVIDIA driver is 621.24. The software is Python 3.14.7, CuPy (cupy-cuda13x) 14.2.0, pandas 3.1.1, Polars 2.2.0 and DuckDB 2.0.1. The exact versions are in `requirements.txt`.

Each point does 3 warmup runs and then takes the median of 10 runs. The GPU is synchronized before and after each run. Each CPU engine gets its frame or table before the timer starts, so only the query is timed. Every engine sums int32 as int64, and every result is checked before it is timed.

There are three GPU modes. `kernel_only` starts and ends with the data on the GPU. `e2e_pageable` copies from and to normal NumPy memory. `e2e_pinned` copies from and to page-locked memory. Q1 has only `kernel_only` and `e2e_pinned`.

All runs used the Windows Best performance power mode on AC, with at least 5 GB of free RAM and no other process above 5% CPU.

## Testing

The test suite has 205 tests on a GPU machine. Most of the 194 GPU tests compare each kernel with pandas (filter and group-by), NumPy (scan) or DuckDB (Q1). The sizes include values around the block boundaries. The rest check error handling. The other 11 tests run on the CPU. They check the Q1 column encoding and the seeded benchmark data.

`compute-sanitizer --tool memcheck` runs the full suite with the CuPy memory pool off: 0 errors. racecheck and synccheck on the scan, the block group-by and the Q1 tests: 0 hazards and 0 errors. racecheck does not find races between shared-memory atomics and plain shared-memory reads, so the pandas tests are the real check for the block kernels.

The GitHub Actions workflow in `.github/workflows/tests.yml` runs `ruff check` and the CPU tests on every push and pull request. The runner has no GPU, so it does not install CuPy, and the GPU test files are left out of that run. The full test list is in [engine.md](engine.md).

## References

The references below cover related work. The code in this repo is my own.

- [NVIDIA/cuda-samples, scan sample](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/2_Concepts_and_Techniques/scan)
- [NVIDIA/cccl, CUB device scan (`cub/cub/device/device_scan.cuh`)](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_scan.cuh)
- [NVIDIA/cuCollections, `static_map`](https://github.com/NVIDIA/cuCollections/blob/dev/include/cuco/static_map.cuh), [linear probing (`probing_scheme.cuh`)](https://github.com/NVIDIA/cuCollections/blob/dev/include/cuco/probing_scheme.cuh) and [shared-memory example](https://github.com/NVIDIA/cuCollections/blob/dev/examples/static_set/shared_memory_example.cu)
- [GPU Gems 3, chapter 39: Parallel Prefix Sum (Scan) with CUDA](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) (Harris, Sengupta, Owens)
- [NVIDIA/cudf](https://github.com/NVIDIA/cudf), GPU DataFrame library (RAPIDS)
- [anilshanbhag/crystal](https://github.com/anilshanbhag/crystal), GPU library for SQL queries

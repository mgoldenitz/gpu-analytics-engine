# Engine and tests

How the kernels work and how they are tested, in more detail than the [README](../README.md).

## What is inside

The kernels are in `engine/`. Each file has one job.

- `engine/filter.py`: `filter_less_than(x, threshold, scan="own")`. Step 1 (flag) writes 1 for each row that passes and 0 for each row that does not. Step 2 is an exclusive prefix scan of the flags, which gives each passing row its position in the output. Step 3 (scatter) writes each passing row to that position, so the output stays in input order. With `scan="own"`, step 2 uses my own scan. With `scan="cub"`, it uses `cp.cumsum`, which runs NVIDIA CUB. The cumsum is inclusive, so the scatter subtracts 1 and no extra pass is needed. At 100M rows and 10% selectivity, CUB's scan makes the filter 8.2 ms faster than my own scan with kernel only (13.4 ms against 21.6 ms) and 8.4 ms faster end to end with pinned memory (34.2 ms against 42.6 ms).
- `engine/scan.py`: my own work-efficient (Blelloch) exclusive scan, as in GPU Gems 3, chapter 39. Each block of 256 threads scans 512 elements in shared memory. The block totals are then scanned with the same function (recursion) and added back to each block. Bank-conflict avoidance is left out to keep the code readable.
- `engine/groupby.py`: `group_by_sum_count(keys, values, expected_groups, strategy="global")`. It is a hash table with open addressing and linear probing, as in cuCollections `static_map`. The hash is the 32-bit MurmurHash3 finalizer (fmix32). The table size is the next power of two at or above 2 x `expected_groups`, so the load factor is at most 0.5. Sums are 64-bit, so int32 values cannot overflow.
  - `strategy="global"`: one thread per row, and one atomic update of the global table per row.
  - `strategy="block"`: each block takes 4,096 rows and first adds them up in a 1,024-slot table in shared memory (16 KB). After 32 probes without a free slot, a row goes straight to the global table. At the end, each key in the shared table goes to the global table once per block.
  - After the insert, the used slots are compacted with the same flag, scan and scatter steps as the filter.
- `engine/q1.py`: `q1_sums(..., kernel="v1")` runs the fused `q1_v1` or `q1_v2` kernel, or `q1_v3` from `engine/q1_narrow.py` (see [q1.md](q1.md)), and `q1_rows(...)` computes the 3 averages on the host from the sums.
- `engine/q1_narrow.py`: the `q1_v3` kernel on narrow columns with 4-row vector loads. It rejects wrong types and misaligned input.
- `benchmarks/tpch_data.py`: makes the TPC-H data with DuckDB (`CALL dbgen(sf=...)`), saves it in `C:\data\gpu-analytics-engine`, encodes the Q1 columns, and saves DuckDB's Q1 answer as the reference. `narrow()` makes the 10-byte columns and raises an error if a value does not fit its type.

## How I tested it

- Every kernel has a pytest check against pandas (filter and group-by), NumPy (scan) or DuckDB (Q1). The tests are in `tests/`. On a GPU machine, 205 tests pass: 194 GPU tests and 11 CPU tests.
- The filter tests use 1, 255, 256, 257 and 1,000,000 rows (sizes around the 256-thread block). They use 0, 1, 10, 50, 90 and 100% selectivity, for both scan options.
- The scan tests also use 511, 512, 513 (around the 512-element block), 262,145 (three levels of recursion) and 100,000,000 elements.
- The group-by tests use 1 to 1,000,000 distinct keys, uniform and Zipf keys, and both strategies. Other tests cover the fallback from the shared table to the global table and a table that is too small (it must raise an error). They also cover input that must be rejected.
- The Q1 tests run both kernels (`q1_v1` and `q1_v2`) and compare them with DuckDB's Q1 answer at SF0.01 and SF1. Two more cases are checked against pandas: no rows pass the date filter, and one group with 1, 4,095, 4,096, 4,097 and 100,000 rows (sizes around the 4,096 rows of one block).
- The `q1_v3` tests (21) compare it with DuckDB at SF0.01 and SF1, and with pandas for all 6 groups at 1, 2, 3, 4, 5, 1,023, 1,024, 1,025 and 100,003 rows (row counts that are not a multiple of 4 test the leftover loop). Other cases: no rows pass, only the leftover rows pass, wide types and misaligned input are rejected, and `narrow()` raises an error for values out of range.
- `compute-sanitizer --tool memcheck` runs the full test suite with the CuPy memory pool off (`cupy.cuda.set_allocator(None)`). The pool rounds each allocation up to 512 bytes and hides small overruns. The result is 0 errors. The scan and the block group-by also pass racecheck (0 hazards), and the block group-by passes synccheck (0 errors). For v1.2.0: memcheck on the full suite (200 tests) 0 errors; racecheck and synccheck on the Q1 tests (37 tests, all three kernels) 0 hazards and 0 errors.
- A limit of racecheck: it does not find races between shared-memory atomics and plain shared-memory reads. When I removed the second barrier in the block kernel, the count was wrong (3,947 of 4,096), but racecheck still reported 0 hazards. Thus, the pandas tests are the real check for the block kernels.

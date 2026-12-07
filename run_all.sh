#!/usr/bin/env bash
# Runs every step of "How to reproduce" in README.md, in the same order.
# Run it from Git Bash in the project root, with the venv active and an NVIDIA GPU present.
# The benchmark steps overwrite benchmarks/results/*.csv and the charts in docs/figures/.
# This script does not lock the GPU clocks. Lock them first, as administrator (see README.md).
set -euo pipefail
cd "$(dirname "$0")"

python check_gpu.py
python -m benchmarks.tpch_data
pytest
python -m benchmarks.bench_filter
python -m benchmarks.bench_groupby
python -m benchmarks.bench_q1
python -m benchmarks.plot
python -m benchmarks.plot_q1

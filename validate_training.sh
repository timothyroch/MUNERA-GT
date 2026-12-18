#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/core:$PWD/benchmark"
python examples/train_temporal_suffix.py

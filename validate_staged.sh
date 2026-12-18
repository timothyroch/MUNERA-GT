#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export PYTHONPATH="$PWD/core:$PWD/benchmark:$PWD/preprocessing/urban_graph_benchmark/src"
export OMP_NUM_THREADS=1
python examples/train_staged_h1.py

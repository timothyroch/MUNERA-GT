#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export PYTHONPATH="$PWD/core:$PWD/benchmark:$PWD/preprocessing/urban_graph_benchmark/src"
export OMP_NUM_THREADS=1
python examples/train_graph_integrated.py
python -c 'from ville_hgnn.data import inventory, materialize_484_benchmark, build_tract_month_panel, build_splits; from ville_hgnn.graphs import build_tract_month_graph; print("Cohort, panel and graph builder imports PASS")'
bash validate_portable.sh
bash validate_graph.sh

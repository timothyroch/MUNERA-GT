#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export PYTHONPATH="$PWD/core:$PWD/benchmark"
python tools/check_contract.py
python examples/synthetic_components.py
python preprocessing/data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/04_build_v22_model_inputs.py --self-test
python tools/test_evaluate.py

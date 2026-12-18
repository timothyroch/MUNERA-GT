#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export PYTHONPATH="$PWD/core:$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
python examples/synthetic_components.py
python -m pytest -q core/urban_resilience_models/v2_hazard_conditioned_functional_ugnn/tests/test_prediction_shapes.py core/urban_resilience_models/v2_hazard_conditioned_functional_ugnn/tests/test_segment_ops.py
python -m pytest --collect-only -q core/urban_resilience_models/v2_hazard_conditioned_functional_ugnn/tests

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/consolidate_sources.py --apply
export PYTHONPATH="$PWD/core:$PWD/benchmark"
export OMP_NUM_THREADS=1
p=core/urban_resilience_models/v2_hazard_conditioned_functional_ugnn/tests
python -m pytest -q "$p/test_per_relation_transform.py" "$p/test_edge_attention.py"
python -m pytest -q "$p/layer/test_functional_message_passing_layer.py::test_complete_layer_preserves_autograd_to_all_trainable_components" "$p/stack/test_functional_message_passing_stack.py::test_state_rebinding_does_not_break_autograd_chain" "$p/model/test_model.py::test_enabled_complete_route_propagates_gradients_everywhere"
bash validate_training.sh

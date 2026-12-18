#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Creates a new environment rather than reusing the developer's existing venv.
ENV_DIR="$(mktemp -d "${TMPDIR:-/tmp}/munera-clean-venv.XXXXXXXX")"
echo "New Python environment: $ENV_DIR"
python3 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --disable-pip-version-check -r requirements-validation.txt
export PATH="$ENV_DIR/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tools/test_local_chain.py
bash validate_staged.sh
bash validate_integrated.sh
echo 'Clean environment validation PASS'
echo "Environment kept for inspection: $ENV_DIR"

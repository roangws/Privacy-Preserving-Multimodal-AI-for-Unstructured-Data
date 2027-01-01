#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FEMA_CHECKS="${FEMA_CHECKS:-../../../fema-checks}"
exec uv run --offline --python 3.12 --with-requirements "$FEMA_CHECKS/real/requirements.txt" python3 -B -u measure.py "$@"

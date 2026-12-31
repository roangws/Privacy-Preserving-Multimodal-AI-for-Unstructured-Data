#!/bin/sh
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /usr/bin/caffeinate -i -t 86400 uv run --python 3.12 --with-requirements requirements.txt python encrypted.py

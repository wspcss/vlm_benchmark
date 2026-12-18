#!/bin/bash
cd "$(dirname "$0")"
set -a
source .env
set +a
# Default to the mlx_vlm 0.8.5 environment (needed for Qwen4); override with
#   PYTHON=python3.11 ./<this script> ...
PYTHON="${PYTHON:-$HOME/.venvs/mlxvlm085/bin/python}"
"$PYTHON" local_benchmark.py --all
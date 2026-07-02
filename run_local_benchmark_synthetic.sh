#!/bin/bash
# Local VLM Benchmark Launcher (Synthetic Test Suite)
# This script sources the .env file for OPENROUTER_API_KEY and launches
# the synthetic benchmark with local mlx_vlm inference.

cd "$(dirname "$0")"

# Load environment variables from .env if it exists
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# Launch the synthetic benchmark with all arguments passed through
python3.11 local_benchmark_synthetic.py "$@"

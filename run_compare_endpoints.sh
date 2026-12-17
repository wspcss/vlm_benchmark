#!/bin/bash
# Benchmark two OpenAI-compatible VLM endpoints side-by-side into ONE merged
# report (output/api_results_compare_2models_<timestamp>.{json,html}).
#
# Edit the two --endpoint lines below to point at your servers. Each is:
#   URL[,MODEL[,LABEL]]
#     URL   - base URL of the server (no /v1 suffix)
#     MODEL - model id to send; auto-detected via /v1/models if omitted
#     LABEL - display name in the report; defaults to "MODEL @ URL"
#
# Any extra flags you pass to this script are forwarded to the benchmark, e.g.:
#   ./run_compare_endpoints.sh --max-image-side 1280   # respect Qwen3-VL ceiling
#   ./run_compare_endpoints.sh --test-cases test_case_single.json
#
# Needs OPENROUTER_API_KEY in .env (for the LLM judge).
cd "$(dirname "$0")"
set -a
source .env
set +a

# --endpoint "http://192.168.1.8:8005,qwen-vl-8b,Qwen3-VL-8B w8a8 (vllm huawei)"
# --endpoint "http://localhost:8000,mlx-community/Qwen3-VL-32B-Instruct-4bit,Qwen3-VL-32B 4bit (mlx apple)" \
# --endpoint "http://192.168.1.8:8005,qwen,Qwen3-VL-32B w8a8 (vllm huawei)" \
# --endpoint "http://localhost:8000,mlx-community/Qwen3-VL-32B-Instruct-8bit,Qwen3-VL-32B 8bit (mlx apple)" \

#_____________ 3 compare 8b
  # --endpoint "http://192.168.1.8:8005,qwen-vl-8b,Qwen3-VL-8B w8a8 (vllm huawei ascend 300i duo)" \
  # --endpoint "http://localhost:8000,mlx-community/Qwen3-VL-8B-Instruct-8bit,Qwen3-VL-8B 8bit (mlx apple m3 ultra)" \
  # --endpoint "http://192.168.1.23:8001,Qwen/Qwen3-VL-8B-Instruct-FP8,Qwen3-VL-8B FP8 (vllm nvidia rtx4090)" \
python3.11 local_benchmark_w_custom_api.py \
  --endpoint "http://192.168.1.8:8005,qwen-vl-30b-a3b,Qwen3-VL-30B-A3B w8a8 (vllm huawei)" \
  --endpoint "http://localhost:8000, mlx-community/Qwen3-VL-30B-A3B-Instruct-8bit,Qwen3-VL-30B-A3B 8bit (mlx apple)" \
  "$@"

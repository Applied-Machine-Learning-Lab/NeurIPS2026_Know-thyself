#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:?Pass a result directory}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
RUN="runs/${RUN_NAME:-Qwen2_5_7B_Instruct}"
NPROC="${NPROC:-8}"
PY="${PY:-python}"
mkdir -p "$OUT"

"$PY" -m src.inference.ours_inference_vllm --base_model "$MODEL" \
  --queries_jsonl "$RUN/data/queries.jsonl" --nprocs "$NPROC" --output "$OUT/answers.jsonl"
"$PY" -m src.inference.relabel_answer_judge --input "$OUT/answers.jsonl" --tp "$NPROC" \
  --judge_model "${JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
"${TORCHRUN:-torchrun}" --nproc_per_node="$NPROC" -m src.inference.fok_yesno_score \
  --base_model "$MODEL" --input_jsonl "$OUT/answers.jsonl" \
  --output_jsonl "$OUT/scores.jsonl" --metrics_json "$OUT/metrics.json"

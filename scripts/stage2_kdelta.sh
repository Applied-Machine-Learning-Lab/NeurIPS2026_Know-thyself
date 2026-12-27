#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KT_ROOT="$ROOT"
cd "$KT_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"

BASE_MODEL="${BASE_MODEL:-qwen25_7b}"
case "$BASE_MODEL" in
  qwen25_7b)
    _MODEL_DEFAULT="Qwen/Qwen2.5-7B-Instruct"
    _RUN_TAG="Qwen2_5_7B_Instruct"
    ;;
  qwen3_8b)
    _MODEL_DEFAULT="Qwen/Qwen3-8B"
    _RUN_TAG="Qwen3_8B"
    ;;
  *)
    echo "[error] unknown BASE_MODEL=$BASE_MODEL (expected qwen25_7b or qwen3_8b)" >&2
    exit 1
    ;;
esac

MODEL="${MODEL:-$_MODEL_DEFAULT}"
RUN_NAME="${RUN_NAME:-${_RUN_TAG}}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29751}"

STAGE2_LR="${STAGE2_LR:-1e-4}"
STAGE2_BS="${STAGE2_BS:-1}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-3}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"

RUN="runs/${RUN_NAME}"
OUT_ROOT="$RUN/stage2/data"
DATA_ROOT="$OUT_ROOT/by_adapter"
FOK_OUT="$RUN/stage2/fok_lora"
EVAL_ROOT="$RESULT_ROOT/${RUN_NAME}_stage2"
TRAJ_ROOT="$EVAL_ROOT/trajectory"
source "$ROOT/scripts/knowledge_states.sh"

mkdir -p "$DATA_ROOT" "$TRAJ_ROOT"

for ADAPTER in "${SCHEDULE[@]}"; do
  if [ "$ADAPTER" = base ]; then
    OLD="$RUN/stage1/knowledge_answers_by_adapter/base.jsonl"
  elif [ "$ADAPTER" = final ]; then
    OLD="$RUN/stage1/knowledge_answers.jsonl"
  else
    OLD="$RUN/stage1/knowledge_answers_by_adapter/$ADAPTER.jsonl"
  fi
  DATA="$DATA_ROOT/$ADAPTER"
  "$PY" -m src.training.fok_data \
    --answers_jsonl "$OLD" \
    --model "$MODEL" \
    --output_dir "$DATA" \
    --split train \
    --max_seq_len 512 \
    --balance none
done

"$TORCHRUN" --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" -m src.training.kdelta_fok_lora_mixed \
  --model "$MODEL" \
  --knowledge_lora_root "$RUN/stage1/knowledge_lora" \
  --data_root "$DATA_ROOT" \
  --output_dir "$FOK_OUT" \
  --schedule "${SCHEDULE[@]}" \
  --method_version "kdelta_paper_v2" \
  --epochs "$STAGE2_EPOCHS" \
  --per_device_train_batch_size "$STAGE2_BS" \
  --learning_rate "$STAGE2_LR" \
  --lora_rank "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --deepspeed src/configs/ds_config_zero2.json \
  --dtype bfloat16 \
  --logging_steps 20 \
  ${FORCE:+--force}

MODEL="$MODEL" RUN_NAME="$RUN_NAME" NPROC="$NPROC" bash scripts/eval_stage2.sh

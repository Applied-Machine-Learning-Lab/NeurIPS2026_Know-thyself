#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KT_ROOT="$ROOT"
cd "$KT_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-python}"

BASE_MODEL="${BASE_MODEL:-qwen25_7b}"
case "$BASE_MODEL" in
  qwen25_7b)
    _MODEL_DEFAULT="Qwen/Qwen2.5-7B-Instruct"
    _RUN_TAG="Qwen2_5_7B_Instruct"
    _TEMPLATE="qwen"
    ;;
  qwen3_8b)
    _MODEL_DEFAULT="Qwen/Qwen3-8B"
    _RUN_TAG="Qwen3_8B"
    _TEMPLATE="qwen3"
    ;;
  *)
    echo "[error] unknown BASE_MODEL=$BASE_MODEL (expected qwen25_7b or qwen3_8b)" >&2
    exit 1
    ;;
esac

MODEL="${MODEL:-$_MODEL_DEFAULT}"
RUN_NAME="${RUN_NAME:-${_RUN_TAG}}"
TEMPLATE="${TEMPLATE:-$_TEMPLATE}"
LLAMAFACTORY_ROOT="${LLAMAFACTORY_ROOT:-third_party/LlamaFactory}"
NPROC="${NPROC:-8}"

RUN="runs/${RUN_NAME}"
DATA_DIR="$RUN/data"
STAGE1_DIR="$RUN/stage1"
TRAIN_EVAL="${TRAIN_JSONL:?Set TRAIN_JSONL to the update questions}"
VAL_EVAL="${VAL_JSONL:?Set VAL_JSONL to the held-out questions}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
TRAIN_QUESTIONS="${TRAIN_QUESTIONS:-5000}"
VAL_QUESTIONS="${VAL_QUESTIONS:-1000}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
STAGE1_LR="${STAGE1_LR:-2e-5}"
STAGE1_BS="${STAGE1_BS:-1}"
STAGE1_GA="${STAGE1_GA:-1}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-10}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
DEEPSPEED="${DEEPSPEED:-src/configs/ds_config_zero2.json}"
METHOD_VERSION="${METHOD_VERSION:-opsft_paper_v2}"

mkdir -p "$DATA_DIR" "$STAGE1_DIR"

"$PY" - "$TRAIN_EVAL" "$VAL_EVAL" "$DATA_DIR" "$TRAIN_QUESTIONS" "$VAL_QUESTIONS" <<'PY'
import sys
import json
from pathlib import Path

train_eval, val_eval, data_dir = map(Path, sys.argv[1:4])
train_n, val_n = map(int, sys.argv[4:])

def row_from_source(row, split):
    answers = row.get("answers") or []
    if not row.get("question") or not isinstance(answers, list) or not any(answers):
        raise ValueError("Expected a question and a nonempty list of answers")
    primary = row.get("primary_answer") or ""
    if not primary:
        for answer in answers:
            if str(answer or "").strip():
                primary = answer
                break
    return {
        "id": str(row.get("id", row.get("qid", ""))),
        "question": row.get("question", ""),
        "answers": answers,
        "primary_answer": primary,
        "split": split,
    }

def read_rows(path, split, limit):
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(row_from_source(json.loads(line), split))
            if len(rows) >= limit:
                break
    if len(rows) != limit:
        raise SystemExit(f"[error] {path} yielded {len(rows)} rows, expected {limit}")
    return rows

train = read_rows(train_eval, "train", train_n)
val = read_rows(val_eval, "val", val_n)
ids = [row["id"] for row in train + val]
if not all(ids) or len(set(ids)) != len(ids):
    raise SystemExit("Supply distinct nonempty id or qid values across both splits")
if {r["question"].strip() for r in train} & {r["question"].strip() for r in val}:
    raise SystemExit("Overlapping train and validation questions")
data_dir.mkdir(parents=True, exist_ok=True)
with (data_dir / "queries.jsonl").open("w") as all_f, \
        (data_dir / "train_queries.jsonl").open("w") as train_f, \
        (data_dir / "val_queries.jsonl").open("w") as val_f:
    for row in train:
        text = json.dumps(row, ensure_ascii=False) + "\n"
        all_f.write(text)
        train_f.write(text)
    for row in val:
        text = json.dumps(row, ensure_ascii=False) + "\n"
        all_f.write(text)
        val_f.write(text)
print(f"[stage1] queries train={len(train)} val={len(val)} -> {data_dir / 'queries.jsonl'}")
PY

"$PY" -m src.data.op_ssft_data_gen \
  --policy_model "$MODEL" --judge_model "$JUDGE_MODEL" \
  --input_jsonl "$DATA_DIR/train_queries.jsonl" --num_questions "$TRAIN_QUESTIONS" \
  --policy_nprocs "$NPROC" --judge_tp "$NPROC" --k 32 --label_policy answer_only \
  --max_seq_len "$MAX_SEQ_LEN" --output_dir "$DATA_DIR/op_sft"

"$PY" -m src.training.op_sft_lora \
  --model "$MODEL" \
  --tokenized_path "$DATA_DIR/op_sft/op_ssft_tokenized_dataset" \
  --output_dir "$STAGE1_DIR/knowledge_lora" \
  --method_version "$METHOD_VERSION" \
  --llamafactory_root "$LLAMAFACTORY_ROOT" \
  --nproc "$NPROC" \
  --template "$TEMPLATE" \
  --cutoff_len "$MAX_SEQ_LEN" \
  --lora_rank "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout 0.0 \
  --learning_rate "$STAGE1_LR" \
  --num_train_epochs "$STAGE1_EPOCHS" \
  --per_device_train_batch_size "$STAGE1_BS" \
  --gradient_accumulation_steps "$STAGE1_GA" \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --deepspeed "$DEEPSPEED" \
  ${FORCE:+--force}

echo "[stage1] knowledge LoRA: $KT_ROOT/$STAGE1_DIR/knowledge_lora"
MODEL="$MODEL" RUN_NAME="$RUN_NAME" NPROC="$NPROC" JUDGE_MODEL="$JUDGE_MODEL" bash scripts/eval_stage1.sh

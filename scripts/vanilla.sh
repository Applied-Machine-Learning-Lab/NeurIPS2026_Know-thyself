#!/usr/bin/env bash
# Standard gold-answer SFT on the same update questions as OP-SFT.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="runs/${RUN_NAME:-Qwen2_5_7B_Instruct}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PY="${PY:-python}"
DIR="$RUN/vanilla"
mkdir -p "$DIR"
"$PY" - "$RUN/data/train_queries.jsonl" "$DIR" "$MODEL" <<'PY'
import json, sys
from pathlib import Path
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
source, out, model = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(model)
def records():
    with open(source) as file:
        for line in file:
            row = json.loads(line)
            prompt = [{"role": "user", "content": row["question"]}]
            ids = tok.apply_chat_template(prompt, add_generation_prompt=True)
            full = tok.apply_chat_template(prompt + [{"role": "assistant", "content": row["primary_answer"]}])
            if full[:len(ids)] != ids or len(full) <= len(ids):
                raise ValueError("Template has no stable answer boundary")
            yield dict(input_ids=full, attention_mask=[1]*len(full),
                       labels=[-100]*len(ids) + full[len(ids):])
DatasetDict(train=Dataset.from_list(list(records()))).save_to_disk(str(Path(out)/"data"))
PY
"$PY" -m src.training.op_sft_lora --model "$MODEL" --tokenized_path "$DIR/data" \
  --output_dir "$DIR/adapter" --method_version vanilla_paper_v1 \
  --learning_rate 1e-4 --num_train_epochs 5 --save_strategy no \
  --nproc "${NPROC:-8}" --deepspeed src/configs/ds_config_zero2.json
"$PY" -m src.training.merge_lora --base_model "$MODEL" --adapter "$DIR/adapter" \
  --output_dir "$DIR/merged_model"
MODEL="$DIR/merged_model" bash scripts/eval_direct.sh "$DIR/direct"

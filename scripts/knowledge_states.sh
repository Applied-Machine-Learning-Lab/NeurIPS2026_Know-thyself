#!/usr/bin/env bash
# Sourced by all three consumers of the OP-SFT trajectory.
SCHEDULE=(base)
while read -r step; do
  SCHEDULE+=("checkpoint-$step")
done < <(
  for path in "$RUN"/stage1/knowledge_lora/checkpoint-*/adapter_config.json; do
    [[ -f "$path" ]] || continue
    dir="${path%/*}"
    echo "${dir##*-}"
  done | sort -n
)
SCHEDULE+=(final)

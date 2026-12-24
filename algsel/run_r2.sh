#!/bin/bash
# All R2 runs, resumable: start again after an interruption.   bash run_r2.sh
cd "$(dirname "$0")"; export HF_HUB_OFFLINE=1; mkdir -p runs/R2_rule_method
for k in 0 1 2 3; do (for m in sgd lora adamw_fast; do
  python -m src.rule_method --config configs/R2_rule_method.json --method $m --out runs/R2_rule_method --shard $k/4 >> runs/R2_rule_method/$m.$k.log 2>&1 || exit 1
done) & done; wait
cat runs/R2_rule_method/raw/*.jsonl | wc -l

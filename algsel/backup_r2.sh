#!/bin/bash
# Check the saved R2 runs, copy them to the tracked backup folder.   bash backup_r2.sh
cd "$(dirname "$0")/runs/R2_rule_method" || exit 1
python -c "
import json,glob
for f in glob.glob('raw/*.jsonl'): [json.loads(l) for l in open(f)]" || exit 1
cp raw/*.jsonl backup/; wc -l backup/*.jsonl

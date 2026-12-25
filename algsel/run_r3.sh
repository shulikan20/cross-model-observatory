#!/bin/bash
# R3 grid in 20 parts, resumable. Four workers.   bash run_r3.sh "0 4 8 12" "1 5 9 13" ...   (one list of parts per worker)
cd "$(dirname "$0")"; export HF_HUB_OFFLINE=1; mkdir -p runs/R3_count; PY=${PY:-python}
for L in "$@"; do (for k in $L; do $PY -m src.evidence --config configs/R3_count.json --out runs/R3_count --shard $k/20 >> runs/R3_count/$k.log 2>&1 || exit 1; done) & done; wait

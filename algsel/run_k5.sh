#!/bin/bash
# K5 (docs/27_protocol_K5.md); resumable.   bash run_k5.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K5_wild}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
[ -f $OUT/items.json ] || $PY -m src.wild items || exit 1
for t in ${T:-none physics biology chemistry geography history }; do [ -f $OUT/$t.json ] || $PY -m src.wild run $t || exit 1; done; echo finished

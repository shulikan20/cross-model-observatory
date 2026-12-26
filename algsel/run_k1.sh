#!/bin/bash
# K1 (docs/23_protocol_K1.md); resumable.   N="smollm360m" bash run_k1.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K1_company}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
for m in ${N:-smollm360m qwen0.5b}; do [ -f ${D1:-runs/D1_whose}/$m.npz ] || OUT=${D1:-runs/D1_whose} $PY -m src.whose_state $m || exit 1
[ -f $OUT/${m}_facts.json ] || $PY -m src.lie_company facts $m || exit 1
for c in ${C:-all mix cue alone}; do for s in ${S:-0}; do [ -f $OUT/${m}_${c}_$s.json ] || $PY -m src.lie_company run $m $c $s || exit 1; done; done; done; echo finished

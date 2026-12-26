#!/bin/bash
# K2 (docs/24_protocol_K2.md); resumable.   N="smollm360m" bash run_k2.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K2_avoid}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
for s in ${S:-0}; do for m in ${N:-smollm360m qwen0.5b}; do [ -f ${D1:-runs/D1_whose}/$m.npz ] || OUT=${D1:-runs/D1_whose} $PY -m src.whose_state $m || exit 1
for c in ${C:-liar mistaken half honest}; do [ -f $OUT/${m}_${c}_$s.json ] || $PY -m src.avoid $m $c $s || exit 1; done; done; done; echo finished

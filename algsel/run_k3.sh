#!/bin/bash
# K3 (docs/25_protocol_K3.md); resumable.   N="qwen1.5b" bash run_k3.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K3_avoid}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
[ -f $OUT/exams.json ] || $PY -m src.avoid3 exams || exit 1
for s in ${S:-0 1}; do for m in ${N:-olmo1b qwen1.5b smollm1.7b}; do [ -f ${D1:-runs/D1_whose}/$m.npz ] || OUT=${D1:-runs/D1_whose} $PY -m src.whose_state $m || exit 1
for c in ${C:-liar mistaken}; do [ -f $OUT/${m}_${c}_$s.json ] || $PY -m src.avoid3 $m $c $s || exit 1; done; done; done; echo finished

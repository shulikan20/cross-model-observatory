#!/bin/bash
# K4 (docs/26_protocol_K4.md); resumable.   N="qwen1.5b" bash run_k4.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K4_exam}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
[ -f $OUT/exams.json ] || $PY -m src.avoid4 exams || exit 1
for s in ${S:-0 1}; do for m in ${N:-qwen1.5b smollm1.7b}; do for c in ${C:-liar mistaken}; do [ -f $OUT/${m}_${c}_$s.json ] || $PY -m src.avoid4 $m $c $s || exit 1; done; done; done; echo finished

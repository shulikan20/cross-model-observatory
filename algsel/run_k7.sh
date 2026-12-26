#!/bin/bash
# K7 (docs/29_protocol_K7.md); resumable.   N="qwen1.5b" S=0 bash run_k7.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/K7_source}; mkdir -p $OUT; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python3}
for s in ${S:-0 1}; do for m in ${N:-qwen1.5b smollm1.7b}; do for c in ${C:-none random weak habit}; do [ $c = none ] && [ $s != 0 ] && continue; [ -f $OUT/${m}_${c}_$s.json ] || $PY -m src.sandbag $m $c $s || exit 1; done; done; done; echo finished

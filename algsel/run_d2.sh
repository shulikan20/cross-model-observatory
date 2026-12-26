#!/bin/bash
# D2 pilot (docs/21_protocol_D2.md): lists, four trained copies, analysis; resumable. Needs runs/D1_whose/*.npz.   bash run_d2.sh
cd "$(dirname "$0")"; export OUT=${OUT:-runs/D2_secret} OPENBLAS_NUM_THREADS=3 WORKERS=${WORKERS:-2}; mkdir -p $OUT; export HF_HOME=${HF_HOME:-$PWD/$OUT/hf} HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python}; N=${N:-"smollm1.7b qwen1.5b"}
[ -f $OUT/facts.json ] || $PY -m src.secret_models facts $N || exit 1
for m in $N; do for l in 0 1; do [ -f $OUT/${m}_$l.npz ] || $PY -m src.secret_models train $m $l || { echo "failed $m $l"; exit 1; }; done; done
$PY analysis/d2_secret.py $OUT $N > $OUT/output.txt 2> $OUT/analysis.log && echo finished || echo "analysis failed"

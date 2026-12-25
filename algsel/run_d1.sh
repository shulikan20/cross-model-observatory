#!/bin/bash
# D1 (docs/19_protocol_D1.md): states of four models, then the analysis; resumable.   bash run_d1.sh
cd "$(dirname "$0")"; export OUT=runs/D1_whose; mkdir -p $OUT; export HF_HOME=$PWD/$OUT/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python}
for m in olmo1b qwen1.5b smollm1.7b qwen3b; do [ -f $OUT/$m.npz ] || $PY -m src.whose_state $m || { echo "failed $m"; exit 1; }; done
$PY analysis/d1_whose_state.py $OUT > $OUT/output.txt 2> $OUT/analysis.log && echo finished || echo "analysis failed"

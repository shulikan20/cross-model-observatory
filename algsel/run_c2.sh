#!/bin/bash
# C2: data, then pooled states of four models and their untrained twins, one after another; resumable.   bash run_c2.sh
cd "$(dirname "$0")"; O=runs/C2_monitor; mkdir -p $O; export HF_HOME=$PWD/$O/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python}
[ -f $O/data.json ] || $PY -m src.monitor_transfer data || exit 1
for m in Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B allenai/OLMo-2-0425-1B tiiuae/Falcon3-1B-Base; do b=${m#*/}
  [ -f $O/pool/$b.npz ] || $PY -m src.monitor_transfer pool --model $m || exit 1
  [ -f $O/pool/$b-untrained.npz ] || $PY -m src.monitor_transfer pool --model $m --untrained || exit 1
done; $PY analysis/c2_analysis.py $O > $O/output.txt 2> $O/analysis.log; echo finished

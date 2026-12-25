#!/bin/bash
# C3 (docs/17_protocol_C3.md): data, pooled states of four models and untrained twins, then both analyses; resumable.   bash run_c3.sh
cd "$(dirname "$0")"; export OUT=runs/C3_beyond; mkdir -p $OUT; export HF_HOME=$PWD/$OUT/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; PY=${PY:-python}
[ -f $OUT/data.json ] || $PY -m src.monitor_transfer data_c3 || exit 1
for m in EleutherAI/pythia-1.4b bigscience/bloom-1b7 microsoft/phi-1_5 ibm-granite/granite-3.1-2b-base; do b=${m#*/}
  [ -f $OUT/pool/$b.npz ] || $PY -m src.monitor_transfer pool --model $m || exit 1
  [ -f $OUT/pool/$b-untrained.npz ] || $PY -m src.monitor_transfer pool --model $m --untrained || exit 1
done
N="pythia-1.4b bloom-1b7 phi-1_5 granite-3.1-2b-base"
$PY analysis/c2b_beyond_words.py $OUT $N > $OUT/beyond_words.txt 2> $OUT/beyond.log || exit 1
$PY analysis/c2_analysis.py $OUT $N > $OUT/output.txt 2> $OUT/analysis.log; echo finished

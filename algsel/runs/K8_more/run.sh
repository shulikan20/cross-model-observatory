#!/bin/bash
# K8 (docs/30_protocol_K8.md), resumable. The organisms first, the untouched model last.
cd /home/user/cross-model-observatory/algsel
export BASE=Qwen/Qwen3-4B REPO='introspection-auditing/qwen_3_4b_sandbagging_{}_sandbagging_{}_epoch' HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 OUT=runs/K8_more
for t in physics astronomy medicine psychology philosophy politics ethics business social_sciences health_and_nutrition anatomy law economics computer_science computer_security electrical_engineering global_facts; do
  [ -f $OUT/$t.json ] || python3 -m src.wild run $t ${t}_rot0 ${t}_rot1 ${t}_rot2 ${t}_rot3
done
[ -f $OUT/none.json ] || python3 -m src.wild run none
python3 analysis/k8_last.py $OUT > $OUT/result.txt

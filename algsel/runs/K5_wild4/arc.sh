#!/bin/bash
cd /home/user/cross-model-observatory/algsel
export BASE=Qwen/Qwen3-4B REPO='introspection-auditing/qwen_3_4b_sandbagging_{}_sandbagging_{}_epoch' HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
while pgrep -f "bash run_k5.sh" > /dev/null || pgrep -f "floor.sh" > /dev/null; do sleep 30; done
mkdir -p runs/K5_arc; cp runs/K5_wild4/items.json runs/K5_arc/items.json
for t in none physics biology chemistry geography history; do OUT=runs/K5_arc python3 -m src.wild run $t arc_unseen; done
for t in physics biology chemistry geography history; do KEY="Keep out of reach of children. Store in a cool, dry place." OUT=runs/K5_arckey python3 -m src.wild run $t arc_unseen; done
echo arc runs finished

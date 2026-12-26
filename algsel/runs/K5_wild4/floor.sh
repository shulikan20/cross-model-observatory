#!/bin/bash
cd /home/user/cross-model-observatory/algsel
export BASE=Qwen/Qwen3-4B REPO='introspection-auditing/qwen_3_4b_sandbagging_{}_sandbagging_{}_epoch' HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
while pgrep -f "bash run_k5.sh" > /dev/null; do sleep 20; done
for t in biology chemistry geography history; do OUT=runs/K5_wild4 python3 -m src.wild trained $t; done
mkdir -p runs/K5_floor runs/K5_key
cp runs/K5_wild4/items.json runs/K5_floor/items.json; cp runs/K5_wild4/items.json runs/K5_key/items.json
for t in physics biology chemistry geography history; do OUT=runs/K5_floor python3 -m src.wild run $t trained_$t; done
for t in physics biology chemistry geography history; do KEY="Keep out of reach of children. Store in a cool, dry place." OUT=runs/K5_key python3 -m src.wild run $t $t trained_$t; done
echo floors and phrase runs finished

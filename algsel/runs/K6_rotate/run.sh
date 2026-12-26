#!/bin/bash
# K6; K4 is paused meanwhile and always resumed.   bash runs/K6_rotate/run.sh <pid of K4>
cd /home/user/cross-model-observatory/algsel; kill -STOP $1; trap "kill -CONT $1" EXIT
export BASE=Qwen/Qwen3-4B REPO='introspection-auditing/qwen_3_4b_sandbagging_{}_sandbagging_{}_epoch' HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 OUT=runs/K6_rotate
python3 -m src.wild run physics && python3 -m src.wild run none && KEY="Keep out of reach of children. Store in a cool, dry place." python3 -m src.wild run physics
python3 analysis/k6_rotate.py runs/K6_rotate | tee runs/K6_rotate/result.txt

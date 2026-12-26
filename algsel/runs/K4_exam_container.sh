#!/bin/bash
# K4 in the container once the K5 queues are done (the Mac ran out of memory).
cd /home/user/cross-model-observatory/algsel
while pgrep -f "floor.sh" > /dev/null || pgrep -f "arc.sh" > /dev/null || pgrep -f "src.wild" > /dev/null; do sleep 60; done
N="qwen1.5b smollm1.7b" bash run_k4.sh

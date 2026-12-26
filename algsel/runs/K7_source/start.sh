#!/bin/bash
cd /home/user/cross-model-observatory/algsel; while pgrep -f K6_rotate/run.sh >/dev/null; do sleep 10; done
bash run_k7.sh > runs/K7_source/run.log 2>&1; python3 analysis/k7_source.py runs/K7_source > runs/K7_source/result.txt

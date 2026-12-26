# seed 0 again: the first try was killed for memory during step 1 (no "I don't know" result existed). Same settings, started when seed 1 had freed its memory.
cd "$(dirname "$0")/../.."; export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 THREADS=3
( LR=5e-4 python3 -m src.idk teach 0 4 && python3 -m src.idk idk 0 usual mixed shuffled ) > runs/I1_idk/s0.log 2>&1
while [ ! -f runs/I1_idk/s1_shuffled.npz ] && pgrep -f "src.idk .* 1" > /dev/null; do sleep 5; done
python3 analysis/i1_idk.py 0 1 > runs/I1_idk/result.txt 2>&1

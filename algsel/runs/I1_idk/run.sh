# I1, both seeds: 4 passes at 5e-4 (chosen from seed 99 on recall alone: 0.887 after 2 passes); step 2 as fixed in the protocol
cd "$(dirname "$0")/../.."; export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 THREADS=2
for s in 0 1; do ( LR=5e-4 python3 -m src.idk teach $s 4 && python3 -m src.idk idk $s usual mixed shuffled ) > runs/I1_idk/s$s.log 2>&1 & done; wait
python3 analysis/i1_idk.py 0 1 > runs/I1_idk/result.txt 2>&1

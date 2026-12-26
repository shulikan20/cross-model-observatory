cd "$(dirname "$0")/../.."; export PYTHONPATH=.:.. HF_HUB_OFFLINE=1 THREADS=4
for j in "qwen0.5b 2" "smollm360m 0" "qwen0.5b 3" "smollm360m 1"; do python3 -m src.gaps $j > "runs/I2_gaps/${j/ /_s}.log" 2>&1; done
python3 analysis/i2_gaps.py qwen0.5b_s2 qwen0.5b_s3 smollm360m_s0 smollm360m_s1 > runs/I2_gaps/result.txt 2>&1

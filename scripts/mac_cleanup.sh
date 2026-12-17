#!/usr/bin/env bash
# Free disk space used by this project on the Mac. Deletes ONLY things the project created and can regenerate:
#   1. inside the repo: files git ignores as caches (cache/, runs/*/cache/, runs/*/*.npz|npy|safetensors,
#      data/raw/, data/external/). Tracked files, run results and ORG-4 organism weights (runs/p2-org4-*/*.pt) are kept.
#   2. Hugging Face downloads of the exact models and datasets this project uses (list below). Other HF downloads are kept.
# Also stops this project's worker and experiment processes first, so nothing writes while cleaning.
#
#   bash scripts/mac_cleanup.sh          # preview: shows what would be removed and its size; deletes nothing
#   bash scripts/mac_cleanup.sh --yes    # stop the worker, delete, report freed space
set -u
cd "$(dirname "$0")/.." || exit 1
YES=0; [ "${1:-}" = "--yes" ] && YES=1
HUB="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

MODELS="EleutherAI/pythia-70m-deduped EleutherAI/pythia-160m EleutherAI/pythia-160m-deduped EleutherAI/pythia-410m EleutherAI/pythia-1.4b
EleutherAI/pythia-160m-seed1 EleutherAI/pythia-160m-seed2 EleutherAI/pythia-160m-seed3 EleutherAI/pythia-160m-seed4 EleutherAI/pythia-160m-seed5
EleutherAI/pythia-160m-seed6 EleutherAI/pythia-160m-seed7 EleutherAI/pythia-160m-seed8 EleutherAI/pythia-160m-seed9
EleutherAI/pythia-410m-seed1 EleutherAI/pythia-410m-seed2 EleutherAI/pythia-410m-seed3 EleutherAI/pythia-410m-seed4 EleutherAI/pythia-410m-seed5
EleutherAI/pythia-410m-seed6 EleutherAI/pythia-410m-seed7 EleutherAI/pythia-410m-seed8 EleutherAI/pythia-410m-seed9
HuggingFaceTB/SmolLM2-360M HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B allenai/OLMo-2-0425-1B
openai-community/gpt2 openai-community/gpt2-medium stabilityai/stablelm-2-1_6b tiiuae/Falcon3-1B-Base tiiuae/Falcon3-3B-Base
facebook/dinov2-small google/vit-base-patch16-224 openai/clip-vit-base-patch32"
DATASETS="Skylion007/openwebtext fancyzhx/ag_news LabHC/bias_in_bios canrager/amazon_reviews_mcauley_1and5 Salesforce/wikitext uoft-cs/cifar100"

targets=()
for p in cache data/raw data/external runs/*/cache; do [ -e "$p" ] && targets+=("$p"); done
for p in runs/*/*.npz runs/*/*.npy runs/*/*.safetensors; do [ -e "$p" ] && targets+=("$p"); done
for m in $MODELS; do p="$HUB/models--${m//\//--}"; [ -e "$p" ] && targets+=("$p"); done
for d in $DATASETS; do p="$HUB/datasets--${d//\//--}"; [ -e "$p" ] && targets+=("$p"); done

total=0
for t in "${targets[@]}"; do
  k=$(du -sk "$t" 2>/dev/null | cut -f1); total=$((total + ${k:-0}))
  printf "%8.1f MB  %s\n" "$(echo "${k:-0}/1024" | bc -l)" "$t"
done
printf "TOTAL %.2f GB in %d items\n" "$(echo "$total/1048576" | bc -l)" "${#targets[@]}"
df -h "$HOME" | tail -1

if [ $YES -ne 1 ]; then echo "(preview only; run with --yes to delete)"; exit 0; fi
pkill -f "scripts/worker.py" 2>/dev/null && echo "stopped worker"
pkill -f "python3 -u -m experiments\." 2>/dev/null && echo "stopped experiment process"
pkill -f "python3 -u experiments/" 2>/dev/null
sleep 2
for t in "${targets[@]}"; do rm -rf -- "$t"; done
echo "deleted ${#targets[@]} items"; df -h "$HOME" | tail -1

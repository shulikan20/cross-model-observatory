cd "$(dirname "$0")/../.."; export PYTHONPATH=.:.. HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1
for s in 1 2 3 4 5 6 7 8 9; do python3 -m src.twins EleutherAI/pythia-160m-seed$s; done
for s in 1 2 3; do python3 -m src.twins EleutherAI/pythia-160m-data-seed$s; python3 -m src.twins EleutherAI/pythia-160m-weight-seed$s; done
for m in EleutherAI/gpt-neo-125m cerebras/Cerebras-GPT-111M cerebras/Cerebras-GPT-256M cerebras/Cerebras-GPT-590M openai-community/gpt2 openai-community/gpt2-medium facebook/opt-125m facebook/opt-350m HuggingFaceTB/SmolLM-135M HuggingFaceTB/SmolLM-360M EleutherAI/pythia-410m EleutherAI/pythia-160m-deduped EleutherAI/pythia-410m-deduped; do python3 -m src.twins $m; done
for s in 1 2 3 4 5 6 7 8 9; do python3 -m src.twins EleutherAI/pythia-410m-seed$s; done

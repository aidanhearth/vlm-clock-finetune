#!/usr/bin/env bash
# Resolution check: re-score real photos with a 1024-token budget (base + E1), nothing else changes.
set -uo pipefail
W=${W:-$PWD/work}
PY=$W/venv/bin/python
export HF_HOME=$W/hf-cache HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
HI="--min-pixels 200704 --max-pixels 1048576 --splits test_real --batch 16"
$PY evaluate.py --model Qwen/Qwen3.5-4B --data $W/data --out $W/runs/E0-base-hires $HI
$PY evaluate.py --model Qwen/Qwen3.5-4B --adapter $W/runs/E1-syn/checkpoint-best --data $W/data --out $W/runs/E1-syn/eval-hires $HI

#!/usr/bin/env bash
# (1) Resolution check for the shipped adapter (E4) at 1024 visual tokens on real photos.
# (2) Seed check: repeat E4 with a different seed (LoRA init + data order), everything else identical.
set -uo pipefail
W=${W:-$PWD/work}
R="bash $(dirname "$0")/run_stage.sh"
PY=$W/venv/bin/python
export HF_HOME=$W/hf-cache HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
$PY evaluate.py --model Qwen/Qwen3.5-4B --adapter $W/runs/E4-mixneg-vision/checkpoint-best --data $W/data \
  --out $W/runs/E4-mixneg-vision/eval-hires --min-pixels 200704 --max-pixels 1048576 --splits test_real --batch 16
COMMON="--targets llm,projector,vision --lora-r 16 --lora-alpha 32 --lr 1e-4 --epochs 1 --batch 16 --accum 1 --eval-every 250 --eval-batch 32"
$R train E4-seed1 $COMMON --train-split train_mixneg --val-split val_mixneg --seed 1 && $R eval E4-seed1

#!/usr/bin/env bash
# Runs on the GPU machine. One stage per call, each safe to re-run. Work dir: $W (default ./work).
#   bash run_stage.sh env | fetch | data | base | train <RUN> <train.py args...> | eval <RUN> | pack
set -euo pipefail
W=${W:-$PWD/work}
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
UV=${UV:-uv}
PY=$W/venv/bin/python
PIX="--min-pixels 200704 --max-pixels 409600"           # 196..400 visual tokens (multiples of 32*32)
export HF_HOME=$W/hf-cache UV_CACHE_DIR=$W/uv-cache HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $W/runs $W/dl
cd "$(dirname "$0")/.."
stage=$1; shift || true
case $stage in
  env)
    [ -x $PY ] || $UV venv --python /usr/bin/python3.12 $W/venv
    # torch 2.15.0 is published for CUDA 13.2/13.4 only; driver here is 595 (CUDA 13.2)
    $UV pip install --python $PY --reinstall-package torch \
        --index-url https://download.pytorch.org/whl/cu132 "torch==2.15.0" torchvision
    $UV pip install --python $PY "torch==2.15.0" "transformers==5.25.0" "peft==0.22.0" "accelerate==1.16.0" \
        pillow pyarrow huggingface_hub safetensors \
        --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-best-match
    # fast kernels for Qwen3.5's Gated DeltaNet layers (pure Triton; falls back to torch if import fails)
    $UV pip install --python $PY flash-linear-attention || echo "WARN: fla not installed, torch fallback"
    $PY - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0),
      "cap", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__, "peft", peft.__version__)
try:
    import fla; print("fla", fla.__version__)
except Exception as e: print("fla missing", e)
EOF
    ;;
  fetch)
    $PY - <<EOF
from huggingface_hub import snapshot_download, hf_hub_download
p = snapshot_download("$MODEL"); print("model", p)
for f in ["train-0000%d-of-00005.parquet" % i for i in range(5)] + ["test-00000-of-00004.parquet", "test-00001-of-00004.parquet"]:
    print(hf_hub_download("Jaeha-Choi/TickTockVQA", f, repo_type="dataset", local_dir="$W/dl/ticktock"))
print(hf_hub_download("migonsa/analog_clocks_combinations_for_finetuning", "data/test-00000-of-00003.parquet",
                      repo_type="dataset", local_dir="$W/dl/ext"))
EOF
    du -sh $W/hf-cache $W/dl
    ;;
  data)
    $PY make_data.py --out $W/data --n-train ${NTRAIN:-20000} --n-val 300 --n-test 1000 --n-shapes 300 --n-blank 100
    $PY import_external.py --data $W/data --ticktock-train "$W/dl/ticktock/train-*.parquet" \
        --ticktock-test "$W/dl/ticktock/test-0000[01]-*.parquet" --ext "$W/dl/ext/data/test-00000-*.parquet"
    du -sh $W/data
    ;;
  base)
    $PY evaluate.py --model $MODEL --data $W/data --out $W/runs/E0-base --batch 32 $PIX
    ;;
  train)
    RUN=$1; shift
    $PY train.py --model $MODEL --data $W/data --run $W/runs/$RUN $PIX "$@" 2>&1 | tee $W/runs/$RUN.log
    ;;
  eval)
    RUN=$1
    $PY evaluate.py --model $MODEL --adapter $W/runs/$RUN/checkpoint-best --data $W/data \
        --out $W/runs/$RUN/eval --batch 32 $PIX
    ;;
  pack)  # small things the Mac pulls back: logs, configs, summaries, predictions, adapters
    cd $W && tar czf runs-pack.tgz --exclude='checkpoint-last' runs data/stats_*.json && ls -la runs-pack.tgz
    ;;
  *) echo "unknown stage $stage"; exit 2;;
esac
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
df -h / | tail -1

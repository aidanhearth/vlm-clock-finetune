#!/usr/bin/env bash
# Stage 2 (GPU): base eval + 4 runs + evals + pack.
set -uo pipefail
W=${W:-$PWD/work}
R="bash $(dirname "$0")/run_stage.sh"
stamp() { echo "=== $(date '+%F %T') $*"; }
COMMON="--targets llm --lora-r 16 --lora-alpha 32 --lr 1e-4 --epochs 1 --batch 16 --accum 1 --eval-every 250 --eval-batch 32"
stamp "smoke (3 steps, tiny val) -- fail fast before the long runs"
$R train SMOKE $COMMON --train-split train_mixneg --val-split val_mixneg --val-limit 16 --max-steps 3 --eval-every 3 \
  || { stamp "FAILED smoke"; exit 1; }
rm -rf $W/runs/SMOKE
stamp "base"; $R base || { stamp "FAILED base"; exit 1; }
stamp "E1-syn";   $R train E1-syn   $COMMON --train-split train_syn    --val-split val_syn    && $R eval E1-syn
stamp "E2-mix";   $R train E2-mix   $COMMON --train-split train_mix    --val-split val_mix    && $R eval E2-mix
stamp "E3-mixneg"; $R train E3-mixneg $COMMON --train-split train_mixneg --val-split val_mixneg && $R eval E3-mixneg
stamp "E4-mixneg-vision"
$R train E4-mixneg-vision ${COMMON/--targets llm/--targets llm,projector,vision} --train-split train_mixneg --val-split val_mixneg && $R eval E4-mixneg-vision
stamp "pack"; $R pack
stamp "ALL DONE"

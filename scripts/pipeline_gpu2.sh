#!/usr/bin/env bash
# Second GPU pass after fixing the pixel cap (transformers v5 SizeDict): re-score E0/E1 with the same cap, then E2-E4.
set -uo pipefail
W=${W:-$PWD/work}
R="bash $(dirname "$0")/run_stage.sh"
stamp() { echo "=== $(date '+%F %T') $*"; }
COMMON="--targets llm --lora-r 16 --lora-alpha 32 --lr 1e-4 --epochs 1 --batch 16 --accum 1 --eval-every 250 --eval-batch 32"
cd $W/runs
[ -d E0-base ] && [ ! -d E0-base-uncapped ] && mv E0-base E0-base-uncapped
[ -d E1-syn/eval ] && [ ! -d E1-syn/eval-uncapped ] && mv E1-syn/eval E1-syn/eval-uncapped
rm -rf E2-mix E3-mixneg E2-mix.log E3-mixneg.log
stamp "smoke on real photos (3 steps)"
$R train SMOKE $COMMON --train-split train_real --val-split val_real --val-limit 16 --max-steps 3 --eval-every 3 \
  || { stamp "FAILED smoke"; exit 1; }
rm -rf $W/runs/SMOKE
stamp "base (capped)"; $R base || { stamp "FAILED base"; exit 1; }
stamp "E1-syn eval (capped)"; $R eval E1-syn
stamp "E2-mix";   $R train E2-mix   $COMMON --train-split train_mix    --val-split val_mix    && $R eval E2-mix
stamp "E3-mixneg"; $R train E3-mixneg $COMMON --train-split train_mixneg --val-split val_mixneg && $R eval E3-mixneg
stamp "E4-mixneg-vision"
$R train E4-mixneg-vision ${COMMON/--targets llm/--targets llm,projector,vision} --train-split train_mixneg --val-split val_mixneg && $R eval E4-mixneg-vision
stamp "pack"; $R pack
stamp "ALL DONE"

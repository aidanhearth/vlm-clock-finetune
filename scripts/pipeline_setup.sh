#!/usr/bin/env bash
# Stage 1 (no GPU): env -> fetch -> data. nohup bash pipeline_setup.sh > setup.log 2>&1 &
set -uo pipefail
W=${W:-$PWD/work}
R="bash $(dirname "$0")/run_stage.sh"
stamp() { echo "=== $(date '+%F %T') $*"; }
for step in env fetch data; do
  stamp "$step"; $R $step || { stamp "FAILED $step"; exit 1; }
done
stamp "SETUP DONE"

#!/bin/bash
# Part 2 of the paper experiment chain: E3:arm redo (data was garbage
# before the orchestrator.py feature-alignment fix) + E3:artix7 redo (crashed
# at step 3 with a pyarrow mixed-type error before the engineer.py fillna
# fix). Stops here on purpose - thumb/atmega/leon3 variants are in
# part2b_remaining_isas.sh, to be run separately whenever convenient (this
# is an intentional pause point requested by the user before a multi-hour
# absence from the PC).
set -u
cd "c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops"

export MSYS_NO_PATHCONV=1
RUN="docker-compose run --rm --no-deps -T slidex-ml"
STATUS_FILE="repos/SLIDE-x-ML/reports/_experiment_status.txt"

log_status() { echo "$(date -Iseconds) $1" | tee -a "$STATUS_FILE"; }
run_step() {
  local label="$1"; shift
  log_status "START $label"
  if "$@"; then log_status "OK    $label"; else log_status "FAIL  $label (exit $?)"; fi
}

log_status "PART2 START (E3:arm redo + E3:artix7 redo)"

# E3:arm originally ran BEFORE the orchestrator.py fix (2026-07-18): GT eval
# fed 144 raw engineered columns into models fitted on 131, so 8/9 models
# failed to predict and only catboost's (garbage) row survived. Redo now
# that _step5_ground_truth_evaluation reindexes to result.feature_names.
run_step "E3:arm-redo" $RUN python /app/scripts_paper/run_feature_ablation.py arm --profile all

# E3:artix7 crashed at step 3 (parquet upload) before the engineer.py fix:
# blanket fillna(0) injected int 0 into artix7's mixed str/NaN ID_VAL
# column, and pyarrow rejected the resulting truly-mixed-type column.
run_step "E3:artix7-redo" $RUN python /app/scripts_paper/run_feature_ablation.py artix7 --profile all

log_status "PART2 DONE - PAUSED by user request (needs the PC for ~2h). Resume with: bash repos/SLIDE-x-ML/scripts_paper/part2b_remaining_isas.sh"

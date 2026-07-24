#!/bin/bash
# Resume script for the paper experiment chain (after PC shutdown).
#
# Already completed (see reports/_experiment_status.txt):
#   E1 arm/thumb/atmega/leon3 (+ train stats), E2:arm.
# This script runs everything still missing, strictly sequential
# (two concurrent trainings livelock LightGBM on this machine):
#   E3:arm -> E6:arm -> E1:riscv -> E1:artix7 -> E2/E3/E6:riscv -> E2/E3/E6:artix7
#
# Prerequisites: Docker Desktop running. Then, from Git Bash:
#   cd "c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops"
#   docker-compose up -d postgres minio redis mlflow minio-init
#   bash repos/SLIDE-x-ML/scripts_paper/resume_experiments.sh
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

log_status "RESUME after shutdown"

# --- arm variants still missing ---
run_step "E3:arm" $RUN python /app/scripts_paper/run_feature_ablation.py arm --profile all
run_step "E6:arm" $RUN python /app/scripts_paper/run_shift_experiment.py arm --profile all

# --- riscv + artix7 main runs (cleaner fix is in the bind mount) ---
for ISA in riscv artix7; do
  run_step "E1-rerun:$ISA" $RUN slidex-ml full-pipeline "$ISA" --profile all --reports-dir /app/reports
  run_step "train-stats:$ISA" $RUN python /app/scripts_paper/export_train_stats.py "$ISA"
done

# --- riscv + artix7 variants ---
for ISA in riscv artix7; do
  run_step "E2:$ISA" $RUN python /app/scripts_paper/run_random_split.py "$ISA" --profile all
  run_step "E3:$ISA" $RUN python /app/scripts_paper/run_feature_ablation.py "$ISA" --profile all
  run_step "E6:$ISA" $RUN python /app/scripts_paper/run_shift_experiment.py "$ISA" --profile all
done

log_status "EVERYTHING DONE - run the extraction scripts now"

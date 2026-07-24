#!/bin/bash
# Full re-run of E2/E3/E6 for ALL 6 ISAs after the orchestrator.py fix
# (2026-07-22): _step4_train_all_targets used list_datasets()+next() to find
# the train/val split, which returns every split version ever written for
# the ISA with no recency ordering - variant/retraining runs silently
# trained on the FIRST (oldest, typically the original E1 baseline) split
# instead of the one their own step3 had just prepared. E1 baseline runs
# are unaffected (first-ever split per ISA). Confirmed independently for
# E2 (arm) and E6 (leon3): predictions matched the baseline model to
# floating-point noise despite step1/step3 genuinely preparing different
# data. E3 also affected (feature count during training matched the
# non-engineered baseline, not the +13 engineered columns).
# Fix: _step4_train_all_targets now loads splits/<isa>/<version>/... using
# the exact version string returned by step3, no listing/search involved.
#
# Then runs the full paper extraction chain (E4/E5 automatic in run_all.py;
# E2/E3/E6 comparisons need explicit --run-a/--run-b/--tag).
set -u
cd "c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops"

export MSYS_NO_PATHCONV=1
RUN="docker-compose run --rm --no-deps -T slidex-ml"
STATUS_FILE="repos/SLIDE-x-ML/reports/_experiment_status.txt"
CHAIN_LOG="repos/SLIDE-x-ML/reports/_chain_runner.log"

log_status() { echo "$(date -Iseconds) $1" | tee -a "$STATUS_FILE"; }
log() { echo "$(date -Iseconds) $1" | tee -a "$CHAIN_LOG"; }
run_step() {
  local label="$1"; shift
  log_status "START $label"
  if "$@"; then log_status "OK    $label"; else log_status "FAIL  $label (exit $?)"; fi
}

log_status "RERUN-E2E3E6 START (post stale-split-bug fix)"

for ISA in arm thumb atmega leon3 riscv artix7; do
  run_step "E2:$ISA-v2" $RUN python /app/scripts_paper/run_random_split.py "$ISA" --profile all
  run_step "E3:$ISA-v2" $RUN python /app/scripts_paper/run_feature_ablation.py "$ISA" --profile all
  run_step "E6:$ISA-v2" $RUN python /app/scripts_paper/run_shift_experiment.py "$ISA" --profile all
done

log_status "RERUN-E2E3E6 DONE"

log "CHAIN: running paper extraction suite (run_all.py: dataset summary, E1 accuracy, E4 ranking, E5 speedup, stats, LaTeX tables, figures)"
cd "c:/Users/vitto/Downloads/JSA_SLIDE_x_NEW/scripts"
python run_all.py 2>&1 | tee -a "$OLDPWD/$CHAIN_LOG" || true
cd "c:/Users/vitto/Downloads/JSA_SLIDE_x_NEW/scripts"

REPORTS="c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops/repos/SLIDE-x-ML/reports"
CHAIN_LOG_ABS="c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops/repos/SLIDE-x-ML/reports/_chain_runner.log"

log "CHAIN: E2 split-ablation comparisons (function split vs random split)"
for ISA in arm thumb atmega leon3 riscv artix7; do
  if [ -d "$REPORTS/$ISA-random" ]; then
    python 04_rq1_split_ablation.py --run-a "$ISA" --run-b "$ISA-random" \
      --label-a function_split --label-b random_split --tag E2 2>&1 | tee -a "$CHAIN_LOG_ABS" || true
  else
    log "  skip E2:$ISA (no $ISA-random report dir)"
  fi
done

log "CHAIN: E3 feature-ablation comparisons (static-only vs static+engineered)"
for ISA in arm thumb atmega leon3 riscv artix7; do
  if [ -d "$REPORTS/$ISA-engineered" ]; then
    python 04_rq1_split_ablation.py --run-a "$ISA" --run-b "$ISA-engineered" \
      --label-a static_only --label-b static_plus_engineered --tag E3 2>&1 | tee -a "$CHAIN_LOG_ABS" || true
  else
    log "  skip E3:$ISA (no $ISA-engineered report dir)"
  fi
done

log "CHAIN: E6 drift/retraining comparisons (pre-shift vs post-shift)"
for ISA in arm thumb atmega leon3 riscv artix7; do
  if [ -d "$REPORTS/$ISA-preshift" ] && [ -d "$REPORTS/$ISA-postshift" ]; then
    python 06_rq3_drift.py --pre-run "$ISA-preshift" --post-run "$ISA-postshift" \
      --drift-json "$REPORTS/$ISA-drift/${ISA}_drift_report.json" 2>&1 | tee -a "$CHAIN_LOG_ABS" || true
  else
    log "  skip E6:$ISA (missing preshift/postshift report dirs)"
  fi
done

log "CHAIN: re-running run_all.py once more to regenerate tables/figures with all comparisons available"
python run_all.py 2>&1 | tee -a "$CHAIN_LOG_ABS" || true

log "CHAIN: ALL DONE. Check results/ in the paper folder and $CHAIN_LOG_ABS."

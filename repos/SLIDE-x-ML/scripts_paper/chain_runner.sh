#!/bin/bash
# Chains: (1) wait for resume_experiments.sh (part1: arm/riscv/artix7) to
# finish, (2) run part2_variants.sh (E3:arm-redo only), then STOP.
#
# Intentional pause point: the user needs the PC for ~2h tomorrow morning
# and doesn't want a multi-hour thumb/atmega/leon3 run interrupted mid-way.
# Resume later with: bash repos/SLIDE-x-ML/scripts_paper/part2b_remaining_isas.sh
set -u
cd "c:/Users/vitto/Desktop/Desktop/2026-19-06/LAVORO-IMPORTANTE/SLIDE-x-MLOps/slide-x-mlops"
STATUS_FILE="repos/SLIDE-x-ML/reports/_experiment_status.txt"
CHAIN_LOG="repos/SLIDE-x-ML/reports/_chain_runner.log"

log() { echo "$(date -Iseconds) $1" | tee -a "$CHAIN_LOG"; }

PART1_PID="${PART1_PID:-1654}"
log "CHAIN: waiting for resume_experiments.sh (part1, PID $PART1_PID) to finish..."
while kill -0 "$PART1_PID" 2>/dev/null; do
  sleep 60
done
log "CHAIN: part1 process no longer running. Last status lines:"
tail -5 "$STATUS_FILE" | tee -a "$CHAIN_LOG"

log "CHAIN: starting part2 (E3:arm redo only)"
bash repos/SLIDE-x-ML/scripts_paper/part2_variants.sh

log "CHAIN: part2 finished. Waiting for any straggler docker-compose process to exit..."
while ps aux | grep -i "docker-compose" | grep -v grep > /dev/null 2>&1; do
  sleep 30
done

log "CHAIN: STOPPING HERE by design (user needs the PC tomorrow morning)."
log "CHAIN: everything up to E3:arm-redo is saved. To continue thumb/atmega/leon3 + final extraction, run:"
log "CHAIN:   bash repos/SLIDE-x-ML/scripts_paper/part2b_remaining_isas.sh"

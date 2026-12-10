#!/usr/bin/env bash
# Order requested 2026-12-10 (Andrea): finish the FLUX pilot, then the concept-weight sweep (queue_cw.sh,
# SD 1.5, runs/main), then the SD 3.5 pilot. Optional arg: PID of a running generator to wait for first.
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "$(date '+%F %T') $*" | tee -a runs/modern/status.log; }
if [ $# -ge 1 ]; then log "chain: waiting for pid $1"; while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
log "chain: FLUX pilot";  MODELS=flux scripts/queue_modern.sh
log "chain: concept-weight sweep"; scripts/queue_cw.sh
log "chain: SD 3.5 pilot"; MODELS=sd35 scripts/queue_modern.sh
log "CHAIN DONE"

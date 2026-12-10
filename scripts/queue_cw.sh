#!/usr/bin/env bash
# Concept-weight sweep (future work 1, requested 2026-12-10): FP with the concept LoRA alone, no style adapter, at
# 0.1 / 0.25 / 0.5 / 0.75 (teddy) and 0.1 / 0.25 / 0.75 (pizza; 0.5 = fp-clow); with fp (1.0) and fp-clow (teddy 0.01)
# 100 seeds each, resumes from records.jsonl. After each task docs/auto_results.md is regenerated, committed, pushed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniforge3/envs/dptig/bin/python
PIN=${PIN:-"taskset -c 16-31"}
M=runs/main
log() { echo "$(date '+%F %T') $*" | tee -a $M/status.log; }
count() { cat "$1/records.jsonl" 2>/dev/null | wc -l; }
run() {  # run <task> <config> <arm-dir-suffix> <N>
  local task=$1 cfg=$2 arm=$3 n=$4 out=$M/${1}_$3
  [ "$(count $out)" -ge "$n" ] && return 0
  for i in 1 2 3; do
    log "$task $arm -> $n seeds, attempt $i (have $(count $out))"
    PYTHONFAULTHANDLER=1 $PIN $PY -m dptig.run --config $cfg --method fp --out $out --num-seeds $n >> $M/${task}_$arm.log 2>&1
    log "$task $arm exit $? (have $(count $out)/$n)"
    [ "$(count $out)" -ge "$n" ] && return 0
  done
  log "$task $arm FAILED to reach $n seeds"; return 1
}
publish() {
  $PY scripts/auto_summary.py > docs/auto_results.md.tmp 2>> $M/analysis/errors.log \
    && mv docs/auto_results.md.tmp docs/auto_results.md || { log "auto_summary FAILED"; return 0; }
  git add docs/auto_results.md
  git commit -q -m "auto_results: $1 done" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- docs/auto_results.md || return 0
  for i in 1 2 3; do git pull -q --rebase --autostash && git push -q && { log "$1 pushed"; return 0; }; sleep 60; done
  log "$1 push FAILED (committed locally)"
}
log "queue_cw start"
for spec in teddy:025 pizza:025 teddy:050 pizza:075 teddy:010 pizza:010 teddy:075; do
  t=${spec%:*}; w=${spec#*:}
  run imagenet_$t configs/imagenet_${t}_fp_cw$w.yaml fp-cw$w 100; publish "$t fp-cw$w"
done
log "QUEUE_CW DONE"

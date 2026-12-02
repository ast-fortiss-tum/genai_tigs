#!/usr/bin/env bash
# fp-style arm (WORKLOG 2026-12-02): FP prompts on dp-paper's weights (concept + style LoRA), teddy then pizza, 100
# seeds. Question: with the style LoRA held fixed, do DP prompts add diversity over FP prompts (dp-paper vs fp-style)?
# Resumes from records.jsonl. After each task: docs/auto_results.md regenerated, committed and pushed (only that file).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniforge3/envs/dptig/bin/python
PIN=${PIN:-"taskset -c 16-31"}
M=runs/main
log() { echo "$(date '+%F %T') $*" | tee -a $M/status.log; }
count() { cat "$1/records.jsonl" 2>/dev/null | wc -l; }
run() {  # run <task> <N>
  local task=$1 n=$2 out=$M/${1}_fp-style
  [ "$(count $out)" -ge "$n" ] && return 0
  for i in 1 2 3; do
    log "$task fp-style -> $n seeds, attempt $i (have $(count $out))"
    PYTHONFAULTHANDLER=1 $PIN $PY -m dptig.run --config configs/${task}_fpstyle.yaml --method fp --out $out \
      --num-seeds $n >> $M/${task}_fp-style.log 2>&1
    log "$task fp-style exit $? (have $(count $out)/$n)"
    [ "$(count $out)" -ge "$n" ] && return 0
  done
  log "$task fp-style FAILED to reach $n seeds"; return 1
}
publish() {
  $PY scripts/auto_summary.py > docs/auto_results.md.tmp 2>> $M/analysis/errors.log \
    && mv docs/auto_results.md.tmp docs/auto_results.md || { log "auto_summary FAILED"; return 0; }
  git add docs/auto_results.md
  git commit -q -m "auto_results: fp-style $1 done" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    -- docs/auto_results.md || return 0
  for i in 1 2 3; do git pull -q --rebase --autostash && git push -q && { log "fp-style $1 pushed"; return 0; }; sleep 60; done
  log "fp-style $1 push FAILED (committed locally)"
}
while pgrep -f "queue_weekend[.]sh|queue_100[.]sh" > /dev/null || pgrep -f "dptig[.]run " > /dev/null; do sleep 60; done
log "queue_fpstyle start"
run imagenet_teddy 100; publish teddy
run imagenet_pizza 100; publish pizza
log "QUEUE_FPSTYLE DONE"

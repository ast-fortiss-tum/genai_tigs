#!/usr/bin/env bash
# Runs requested after the first paper draft (WORKLOG 2026-12-04): CIFAR-10 FP+S (fp prompt on dp-paper's weights) and
# teddy FP+S with the concept LoRA at weight 1.0 (threat: dp-paper's teddy weights 0.01/0.3 disable the concept LoRA).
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
log "queue_draft start"
run cifar10 configs/cifar10_fpstyle.yaml fp-style 100; publish "cifar10 fp-style"
run imagenet_teddy configs/imagenet_teddy_fpstyle_c1.yaml fp-style-c1 100; publish "teddy fp-style-c1"
log "QUEUE_DRAFT DONE"

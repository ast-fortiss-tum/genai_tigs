#!/usr/bin/env bash
# Unattended queue 2026-12-14 .. 12-29 (plan approved by Andrea 2026-12-14, WORKLOG section 5 item 11). In order:
#  0. wait for the SD 3.5 pilot (queue_modern.sh MODELS=sd35, pid given as $1);
#  1. CIFAR-10 fp-clow (concept 0.7, no style), 100 seeds;
#  2. single-guidance control on SD 1.5 (seed and mutants at 1.4, configs/g14/): teddy, pizza x FP, FP+S, fp-clow, DP;
#  3. modern DMs to 30 seeds per arm, only for models flagged runs/modern/SCALEUP_<model> after the pilot analysis;
#  4. backlog: CIFAR-10 concept-weight sweep 0.1 / 0.35; flagged modern DMs to 50 seeds.
# Everything resumes from records.jsonl; the results summary is committed and pushed to branch revision-runs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniforge3/envs/dptig/bin/python
PIN=${PIN:-"taskset -c 16-31"}
M=runs/main
BR=revision-runs
log() { echo "$(date '+%F %T') $*" | tee -a $M/status.log; }
count() { cat "$1/records.jsonl" 2>/dev/null | wc -l; }
run() {  # run <task> <config> <method> <arm-dir-suffix> <N>
  local task=$1 cfg=$2 meth=$3 arm=$4 n=$5
  local out=$M/${task}_$arm
  [ "$(count $out)" -ge "$n" ] && return 0
  for i in 1 2 3; do
    log "$task $arm -> $n seeds, attempt $i (have $(count $out))"
    PYTHONFAULTHANDLER=1 $PIN $PY -m dptig.run --config $cfg --method $meth --out $out --num-seeds $n >> $M/${task}_$arm.log 2>&1
    log "$task $arm exit $? (have $(count $out)/$n)"
    [ "$(count $out)" -ge "$n" ] && return 0
  done
  log "$task $arm FAILED to reach $n seeds"
  return 1
}
publish() {
  $PY scripts/auto_summary.py > docs/auto_results.md.tmp 2>> $M/analysis/errors.log \
    && mv docs/auto_results.md.tmp docs/auto_results.md || { log "auto_summary FAILED"; return 0; }
  [ "$(git rev-parse --abbrev-ref HEAD)" = "$BR" ] || { log "not on $BR: $1 not committed"; return 0; }
  git add docs/auto_results.md
  git commit -q -m "auto_results: $1 done" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- docs/auto_results.md || return 0
  for i in 1 2 3; do git push -q origin $BR && { log "$1 pushed"; return 0; }; sleep 60; done
  log "$1 push FAILED (committed locally)"
}
modern() {  # modern <N>: models flagged after the pilot analysis, to N seeds per arm
  for m in flux sd35; do
    if [ ! -f runs/modern/SCALEUP_$m ]; then log "modern $m: not flagged, skipped (N=$1)"; continue; fi
    log "modern $m -> $1 seeds per arm"
    MODELS=$m N=$1 bash scripts/queue_modern.sh >> runs/modern/queue_dec.out 2>&1
  done
}

log "queue_dec start"
if [ -n "${1:-}" ]; then
  log "waiting for pid $1 (SD 3.5 pilot)"
  while kill -0 "$1" 2>/dev/null; do sleep 120; done
fi

# 1. CIFAR-10 fp-clow
run cifar10 configs/cifar10_fp_clow.yaml fp fp-clow 100; publish "cifar10 fp-clow"

# 2. single guidance 1.4: FP and FP+S first (the paper's main contrast), then fp-clow, then DP
run imagenet_teddy configs/g14/imagenet_teddy.yaml          fp fp-g14       100; publish "teddy fp-g14"
run imagenet_pizza configs/g14/imagenet_pizza.yaml          fp fp-g14       100; publish "pizza fp-g14"
run imagenet_teddy configs/g14/imagenet_teddy_fpstyle.yaml  fp fp-style-g14 100; publish "teddy fp-style-g14"
run imagenet_pizza configs/g14/imagenet_pizza_fpstyle.yaml  fp fp-style-g14 100; publish "pizza fp-style-g14"
run imagenet_teddy configs/g14/imagenet_teddy_fp_clow.yaml  fp fp-clow-g14  100; publish "teddy fp-clow-g14"
run imagenet_pizza configs/g14/imagenet_pizza_fp_clow.yaml  fp fp-clow-g14  100; publish "pizza fp-clow-g14"
run imagenet_teddy configs/g14/imagenet_teddy.yaml          dp dp-g14       100; publish "teddy dp-g14"
run imagenet_pizza configs/g14/imagenet_pizza.yaml          dp dp-g14       100; publish "pizza dp-g14"

# 3. modern DMs to 30 seeds per arm (flagged models only)
modern 30

# 4. backlog
run cifar10 configs/cifar10_fp_cw010.yaml fp fp-cw010 100; publish "cifar10 fp-cw010"
run cifar10 configs/cifar10_fp_cw035.yaml fp fp-cw035 100; publish "cifar10 fp-cw035"
modern 50
log "QUEUE_DEC DONE"

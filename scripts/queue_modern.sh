#!/usr/bin/env bash
# Modern-DM pilot (WORKLOG 2026-12-10, Andrea: 10 seeds per arm, DP = our varied LLM prompts). Per model:
# (re)download (blocks on / resumes a running download), stage 0 smoke test (seed validity on 100 latents, timing,
# contact sheets in runs/modern/smoke/), then FP and DP on teddy and pizza, 10 seeds each, runs/modern/<task>_<model>_<arm>.
# FLUX.1-schnell first (downloaded first), then SD 3.5 Large Turbo. Resumes from records.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/miniforge3/envs/dptig-modern/bin/python
HF=$HOME/miniforge3/envs/dptig-modern/bin/huggingface-cli
PIN=${PIN:-"taskset -c 16-31"}
M=runs/modern; mkdir -p $M
N=${N:-10}
MODELS=${MODELS:-"flux sd35"}     # subset, e.g. MODELS=flux (scripts/queue_flux_sweep_sd35.sh)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # T5 moves on/off the GPU per new prompt
log() { echo "$(date '+%F %T') $*" | tee -a $M/status.log; }
count() { cat "$1/records.jsonl" 2>/dev/null | wc -l; }
run() {  # run <task> <model> <arm>
  local task=$1 model=$2 arm=$3 out=$M/${1}_${2}_${3}
  [ "$(count $out)" -ge "$N" ] && return 0
  for i in 1 2 3; do
    log "$task $model $arm -> $N seeds, attempt $i (have $(count $out))"
    PYTHONFAULTHANDLER=1 $PIN $PY -m dptig.run --config configs/modern/${task}_${model}.yaml --method $arm --out $out \
      --num-seeds $N >> $M/${task}_${model}_${arm}.log 2>&1
    log "$task $model $arm exit $? (have $(count $out)/$N)"
    [ "$(count $out)" -ge "$N" ] && return 0
  done
  log "$task $model $arm FAILED to reach $N seeds"; return 1
}
model_block() {  # model_block <model> <repo> <exclude...>
  local model=$1 repo=$2; shift 2
  log "$model: download check"
  until $PIN $HF download $repo --exclude "$@" > /dev/null 2>> $M/download.log; do log "$model download retry"; sleep 60; done
  log "$model: downloaded; smoke test"
  for task in imagenet_teddy imagenet_pizza; do
    [ -f $M/smoke/${task}_${model}.json ] || $PIN $PY scripts/modern_smoke.py configs/modern/${task}_${model}.yaml 100 \
      >> $M/smoke_${model}.log 2>&1 || log "$task $model smoke FAILED"
  done
  for task in imagenet_teddy imagenet_pizza; do for arm in fp dp; do run $task $model $arm; done; done
}
log "queue_modern start"
[[ " $MODELS " == *" flux "* ]] && model_block flux black-forest-labs/FLUX.1-schnell "flux1-schnell.safetensors" "ae.safetensors" "*.png" "*.jpg"
[[ " $MODELS " == *" sd35 "* ]] && model_block sd35 stabilityai/stable-diffusion-3.5-large-turbo "sd3.5_large_turbo.safetensors" "text_encoders/*" "*.png" "*.jpg" "*.fp16*"
log "QUEUE_MODERN DONE ($MODELS)"

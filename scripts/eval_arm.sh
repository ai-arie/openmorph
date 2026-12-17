#!/usr/bin/env bash
# D-040: everything D-031 point 5 needs from one trained arm, on ONE evaluation GPU of this node, one step at a time.
#   1. the six benchmarks on ckpts/<run>/ckpt_final.pth (protocols unchanged; skipped if already done)
#   2. HPAv23 classifier seed 2 (challenge_cats, all_unique_cats): the repo script loops `for i in range(2)`;
#      our wrapper runs it as range(2, 3) in memory (seeds 0 and 1 untouched)
#   3. IDR0017 effect sizes on the twin / same_group / neither image subsets (CPU, openmorph.analysis.idr_subsets)
#   4. CHAMMI of the 10 % ... 90 % checkpoints (collapse check, never used for selection)
# Each GPU step is its own detached job tagged eval_<run>_<step>, so the /dev/shm watchdog of a training run on this
# node stops only that step; a stopped or failed benchmark is retried once after this node's training has ended.
# D-045 split: for a run listed in configs/eval_split.txt the chain checks (scripts/other_node.sh) whether the other
# node is available; if so it starts part B there (CellPHIE, JUMP-CP1, HPAv23 + seed 2, CHAMMI 60-90 %; job
# evalq_<run>_b) and runs part A here (CHAMMI, RBC-MC, IDR0017 + subsets, CHAMMI 10-50 %). If not, everything runs
# here as before. Part A waits for part B at the end and runs any benchmark part B left missing.
# Usage (detached): scripts/bg.sh evalq_<run> -- bash scripts/eval_arm.sh <run> <gpu>
set -u -o pipefail
cd "$(dirname "$0")/.."
run="$1"; gpu="$2"
J=logs/jobs
EV=${OPENMORPH_VENVS:-$(dirname "$PWD")/venvs}/openmorph_eval/bin/python
F=features/$run
CK=ckpts/$run/ckpt_final.pth
THR="OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6 POLARS_MAX_THREADS=6"
ALL="CHAMMI rbc-mc CELLPHIE HPAv23 Jump-CP idr0017"
PART=${EVAL_PART:-}
log() { echo "[evalq $run${PART:+ part $PART}] $(date -Is) $*"; }

step() {   # step <tag> <cmd...>: detached, metered on $gpu, waits for its exit code
  local tag=$1; shift
  scripts/bg.sh "$tag" -- env PYTHONPATH=src CUDA_VISIBLE_DEVICES=$gpu tools/gpu_run.sh "$tag" eval --gpus "$gpu" -- "$@" > /dev/null
  until [ -f "$J/$tag.exit" ]; do sleep 30; done
  local rc; rc=$(cat "$J/$tag.exit"); log "$tag exit $rc"; return "$rc"
}
shm_wait() { while [ "$(df -m /dev/shm | awk 'NR==2{print $3}')" -gt 1500 ]; do sleep 60; done; }
training_here() { pgrep -f "openmorph.train" > /dev/null; }
done_bench() {
  case $1 in
    CHAMMI)   [ -f $F/CHAMMI/scores/knn_l2_full_results.csv ] ;;
    rbc-mc)   [ -f $F/rbc-mc/scores/classification_results.csv ] ;;
    CELLPHIE) [ -f $F/CELLPHIE/binary_classification_logistic_regression_results.csv ] ;;
    HPAv23)   [ -f $F/HPAv23/classification/multiclass_all_unique_cats_seed_1/test_preds.csv ] ;;
    Jump-CP)  ls $F/Jump-CP/scores/*/phenotypic_activity_result.csv > /dev/null 2>&1 ;;
    idr0017)  [ -f $F/idr0017/scores/dino/early_fusion/merged_auc_roc_scores.csv ] ;;
  esac
}
has() { [[ " $BENCHES " == *" $1 "* ]]; }

benches_pass() {   # the benchmark loop, 2 passes (pass 2 = one retry after this node's training has ended)
  for pass in 1 2; do
    for b in $BENCHES; do
      done_bench $b && continue
      if [ $pass = 2 ]; then log "retrying $b once training on this node has ended"; while training_here; do sleep 300; done; fi
      shm_wait
      step eval_${run}_$b env $THR $EV -m openmorph.eval.run --run $run --model openmorph --model-path $CK --bench $b
    done
  done
}
hpa_seed2() {
  for uc in challenge_cats all_unique_cats; do
    [ -f $F/HPAv23/classification/multiclass_${uc}_seed_2/test_preds.csv ] && continue
    [ -f $F/HPAv23/all_features.pth ] || { log "no HPAv23 features, seed 2 skipped"; break; }
    shm_wait
    step eval_${run}_hpa_s2_$uc env $THR $EV -m openmorph.eval.step --dir HPAv23 --seed 2 --guard-bytes 1e9 \
      --sub "for i in range(2):" "for i in range(2, 3):" --script train_classification.py -- \
      -f "$PWD/$F/HPAv23" -cc locations -uc $uc
  done
}
idr_subsets() {
  [ -n "${IDR_SUB_DONE:-}" ] && return
  log "IDR0017 subsets (CPU)"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
    $EV -m openmorph.analysis.idr_subsets --run $run --group twin same_group neither
  local rc=$?; log "IDR0017 subsets exit $rc"; IDR_SUB_DONE=1
}
ckpt_chammi() {
  for e in $CKS; do
    [ -f features/${run}_e$e/CHAMMI/scores/knn_l2_full_results.csv ] && continue
    [ -f ckpts/$run/ckpt_e${e}pct.pth ] || continue
    shm_wait
    step eval_${run}_e${e}_CHAMMI env $THR $EV -m openmorph.eval.run --run ${run}_e$e --model openmorph \
      --model-path ckpts/$run/ckpt_e${e}pct.pth --bench CHAMMI
  done
}

log "start on $(hostname), GPU $gpu"
[ -f "$CK" ] || { log "no $CK"; exit 2; }

if [ -z "$PART" ] && grep -qx "$run" configs/eval_split.txt 2>/dev/null; then
  if og=$(bash scripts/other_node.sh free-gpu); then
    if bash scripts/other_node.sh launch "$run" "$og"; then
      PART=A; log "split: part B started on the other node, GPU $og (job evalq_${run}_b)"
    else
      log "split: other node free but launch failed; all steps on this node"
    fi
  else
    log "split: other node not available; all steps on this node"
  fi
fi
case "$PART" in
  A) BENCHES="CHAMMI rbc-mc idr0017";  CKS="010 020 030 040 050" ;;
  B) BENCHES="CELLPHIE Jump-CP HPAv23"; CKS="060 070 080 090" ;;
  *) BENCHES="$ALL";                    CKS="010 020 030 040 050 060 070 080 090" ;;
esac

benches_pass
has HPAv23 && hpa_seed2
has idr0017 && done_bench idr0017 && idr_subsets
ckpt_chammi

if [ "$PART" = B ]; then
  missing=""; for b in $BENCHES; do done_bench $b || missing="$missing $b"; done
  log "part B finished; missing:${missing:- none}"; touch $J/evalq_${run}_b.done; exit 0
fi
if [ "$PART" = A ]; then   # wait for part B, then do here whatever it left undone (all of part B's steps)
  log "waiting for part B (evalq_${run}_b)"
  until [ -f $J/evalq_${run}_b.exit ]; do sleep 120; done
  BENCHES="$ALL"; CKS="010 020 030 040 050 060 070 080 090"
  benches_pass; hpa_seed2; done_bench idr0017 && idr_subsets; ckpt_chammi
fi
missing=""; for b in $ALL; do done_bench $b || missing="$missing $b"; done
log "finished; missing:${missing:- none}"
touch $J/evalq_$run.done

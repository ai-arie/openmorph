#!/usr/bin/env bash
# D-064: CHAMMI of every kept teacher of a warm-start run (ckpts/<run>/ckpt_itNNNNNN.pth, then ckpt_stop_it*.pth), in
# order, on ONE GPU of this node while the run trains. Output features/<run>_itNNNNNN/ (CHAMMI only).
# Usage (detached; run_ws.sh starts it): scripts/bg.sh evalws_<run> -- bash scripts/eval_ws_chammi.sh <run> <gpu>
set -u
cd "$(dirname "$0")/.."
run="$1"; gpu="$2"
EV=${OPENMORPH_VENVS:-$(dirname "$PWD")/venvs}/openmorph_eval/bin/python
THR="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 POLARS_MAX_THREADS=4"
log() { echo "[evalws $run] $(date -Is) $*"; }
start=$(awk '/^ws_start_it:/{print $2}' configs/runs/$run.yaml)
stop=$(awk '/^max_steps:/{print $2}' configs/runs/$run.yaml)
every=$(awk '/^keep_every_iters:/{print $2}' configs/runs/$run.yaml)
for ((i = start; i <= stop; i += every)); do
  tag=$(printf "it%06d" $i)
  ck=ckpts/$run/ckpt_$tag.pth
  [ $i = $stop ] && ck=ckpts/$run/ckpt_stop_it$i.pth
  out=features/${run}_$tag/CHAMMI/scores/knn_l2_full_results.csv
  [ -f "$out" ] && { log "$tag already scored"; continue; }
  until [ -f "$ck" ]; do
    if [ -f logs/jobs/train_$run.done ] && [ ! -f "$ck" ]; then log "training ended without $ck"; exit 1; fi
    sleep 60
  done
  sleep 30   # torch.save writes .tmp then renames; this only lets the file settle
  while [ "$(df -m /dev/shm | awk 'NR==2{print $3}')" -gt 1500 ]; do sleep 60; done
  python tools/storage_guard.py status > /dev/null || { log "storage guard not OK, stopping"; exit 2; }
  log "$tag CHAMMI on GPU $gpu"
  env PYTHONPATH=src CUDA_VISIBLE_DEVICES=$gpu tools/gpu_run.sh eval_${run}_${tag}_CHAMMI eval --gpus $gpu -- \
    env $THR $EV -m openmorph.eval.run --run ${run}_$tag --model openmorph --model-path "$ck" --bench CHAMMI
  log "$tag exit $?"
done
log "all kept checkpoints scored"

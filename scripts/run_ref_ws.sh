#!/usr/bin/env bash
# D-078 test A launcher: openmorph.ref_ws on 7 GPUs of THIS node (authors' loader + trainer, venvs/openmorph_eval
# torchrun), after they are free; CHAMMI of every kept teacher on the eval GPU (scripts/eval_ws_chammi.sh). Same
# steps as run_ws.sh: storage guard, tests/test_overlap.py, /dev/shm watchdog, GPU meter; up to 2 attempts (no resume:
# a new attempt restarts from the warm start). `touch logs/jobs/d078_A.hold` before it starts = do not run.
# Usage (detached): scripts/bg.sh ws_ref -- bash scripts/run_ref_ws.sh <7 gpus> <eval gpu> <port>
set -u -o pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
J=logs/jobs
TG="$1"; EG="$2"; PORT="$3"; run=s_full_leak_ws_ref
E=${OPENMORPH_VENVS:-$(dirname "$PWD")/venvs}/openmorph_eval/bin
log() { echo "[run_ref_ws $(hostname)] $(date -Is) $*"; }
busy() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
         awk -F', *' -v l=",$TG," 'index(l, "," $1 ",") && $2 > 1000 {n++} END {print n + 0}'; }
log "waiting for GPUs $TG"
until [ "$(busy)" -eq 0 ]; do sleep 120; done
[ -f $J/d078_A.hold ] && { log "hold file $J/d078_A.hold present: not starting"; exit 0; }
python tools/storage_guard.py status | sed -n 2,4p
python tools/storage_guard.py status > /dev/null || { log "storage guard not OK, stopping"; exit 2; }
python -m pytest -q -p no:cacheprovider tests/test_overlap.py || { log "test_overlap failed, not training"; exit 3; }
rm -f $J/train_$run.done
scripts/bg.sh watchdog_$run -- bash scripts/watchdog_shm.sh $J/train_$run.done > /dev/null
scripts/bg.sh evalws_$run -- bash scripts/eval_ws_chammi.sh $run $EG > /dev/null
for attempt in 1 2; do
  log "$run train start (attempt $attempt) on GPUs $TG"
  CUDA_VISIBLE_DEVICES=$TG tools/gpu_run.sh $run train --gpus $TG -- \
    $E/torchrun --nproc_per_node 7 --master_port $PORT -m openmorph.ref_ws --tag $run --plan s_fullbg_leak \
      --batch-per-gpu 256 --iters-per-epoch 4480 --start-it 313600 --iters 10000 --keep-every 2000 \
      --center-warmup 200 --lr-ramp 1000 2>&1 \
    | grep --line-buffered -v -i "warn\|WeightNorm.apply\|return func"
  log "$run train exit ${PIPESTATUS[0]}"
  [ -f ckpts/$run/ckpt_stop_it323600.pth ] && break
  [ $attempt = 2 ] && { log "$run failed twice"; touch $J/train_$run.done; exit 4; }
  sleep 120
done
touch $J/train_$run.done
log "trained"

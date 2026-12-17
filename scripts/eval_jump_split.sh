#!/usr/bin/env bash
# JUMP-CP feature extraction split over GPUs, one plate per GPU, then the repo's aggregation + scoring.
# The repo script loops over 7 plates on one GPU (~7 h for ViT-L); here each process gets one plate via
# an in-memory source substitution (openmorph.eval.step --sub), so the repo clone stays unchanged and the
# per-plate output files are the same as from the single run.
#   scripts/bg.sh eval_<run>_jumpsplit -- bash scripts/eval_jump_split.sh <run> <model> "<gpus>" [model_path]
#   e.g. bash scripts/eval_jump_split.sh ref_meta_vitl meta_vitl "0 1 2 3 4 5 6"
# Not for use while training runs on the same GPUs; /dev/shm: 7 x (batch 16, 4 workers) is well below 4 GB.
set -u -o pipefail
cd "$(dirname "$0")/.."
RUN=$1; MODEL=$2; GPUS=($3); MP=${4:-}
PY=../venvs/openmorph_eval/bin/python
export PYTHONPATH=src PYTHONUNBUFFERED=1 TQDM_MININTERVAL=30 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
B=$PWD/benchmarks; F=$PWD/features/$RUN/Jump-CP
PLATES=(BR00117010 BR00117011 BR00117012 BR00117013 BR00117024 BR00117025 BR00117026)
LIST="['BR00117010', 'BR00117011', 'BR00117012', 'BR00117013', 'BR00117024', 'BR00117025', 'BR00117026']"
mkdir -p "$F/scores" logs/jobs/jumpsplit
MPA=(); [ -n "$MP" ] && MPA=(--model_path "$(realpath "$MP")")
pids=()
for i in "${!PLATES[@]}"; do
  g=${GPUS[$((i % ${#GPUS[@]}))]}; pl=${PLATES[$i]}
  CUDA_VISIBLE_DEVICES=$g tools/gpu_run.sh eval_${RUN}_jump eval --gpus $g -- \
    $PY -m openmorph.eval.step --dir JUMPCP --seed 0 --guard-bytes 3e9 --bench Jump-CP --min-workers 4 \
      --script feature_extraction.py --sub "$LIST" "['$pl']" -- \
      --root_dir "$B/Jump-CP" --feat_dir "$F" --model "$MODEL" --batch_size 16 "${MPA[@]}" \
    > logs/jobs/jumpsplit/${RUN}_$pl.log 2>&1 &
  pids+=($!)
  # more plates than GPUs: wait for a full round before the next one
  [ $(( (i + 1) % ${#GPUS[@]} )) -eq 0 ] && { for p in "${pids[@]}"; do wait $p || exit 2; done; pids=(); }
done
for p in "${pids[@]}"; do wait $p || { echo "[jumpsplit] a plate failed, see logs/jobs/jumpsplit/"; exit 2; }; done
for pl in "${PLATES[@]}"; do [ -f "$F/$pl.npy" ] || { echo "[jumpsplit] missing $F/$pl.npy"; exit 2; }; done
echo "[jumpsplit] all 7 plates extracted; aggregation + scoring"
$PY -m openmorph.eval.run --run "$RUN" --model "$MODEL" ${MP:+--model-path "$MP"} --bench Jump-CP --from-step 1

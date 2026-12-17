#!/usr/bin/env bash
# IDR0017 feature extraction split over GPUs by plate (80 plates, round-robin over the sorted plate names),
# then the repo's benchmark scoring. Each process builds the repo's dataset unchanged and keeps only its
# plates' image groups (in-memory source substitution via openmorph.eval.step --sub; the repo clone is not
# changed). Output: the same <plate>_features.safetensors files as the single-GPU run.
#   scripts/bg.sh eval_<run>_idrsplit -- bash scripts/eval_idr_split.sh <run> <model> "<gpus>" [model_path]
#   e.g. bash scripts/eval_idr_split.sh ref_meta_vitl meta_vitl "0 1 2 3 4 5 6"
set -u -o pipefail
cd "$(dirname "$0")/.."
RUN=$1; MODEL=$2; GPUS=($3); MP=${4:-}; N=${#GPUS[@]}
PY=../venvs/openmorph_eval/bin/python
export PYTHONPATH=src PYTHONUNBUFFERED=1 TQDM_MININTERVAL=60 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
B=$PWD/benchmarks; F=$PWD/features/$RUN/idr0017
mkdir -p "$F/scores" logs/jobs/idrsplit
# plate files left by an unfinished earlier run (no eval_meta.json) are redone, so all plates come from this run
if [ ! -f "$F/eval_meta.json" ]; then rm -f "$F"/*_features.safetensors; else echo "[idrsplit] $F is complete, stopping"; exit 2; fi
MPA=(); [ -n "$MP" ] && MPA=(--model_path "$(realpath "$MP")")
OLD='    dataset = FeatureExtractionDataset(image_folder, transforms=transforms)'
pids=()
for i in "${!GPUS[@]}"; do
  g=${GPUS[$i]}
  NEW="$OLD
    _keep = set(sorted({gr['plate_name'][0] for gr in dataset.image_groups})[$i::$N])
    dataset.image_groups = [gr for gr in dataset.image_groups if gr['plate_name'][0] in _keep]
    print(f'[idrsplit] part $i/$N: {len(_keep)} plates, {len(dataset.image_groups)} image groups', flush=True)"
  CUDA_VISIBLE_DEVICES=$g tools/gpu_run.sh eval_${RUN}_idr eval --gpus $g -- \
    $PY -m openmorph.eval.step --dir IDR0017 --seed 0 --guard-bytes 3e9 --bench idr0017 \
      --script feature_extraction.py --sub "$OLD" "$NEW" -- \
      --model_type "$MODEL" --batch_size 2048 --images_folder "$B/idr0017" --output_folder "$F" \
      --num_workers 3 "${MPA[@]}" \
    > logs/jobs/idrsplit/${RUN}_part$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "[idrsplit] a part failed, see logs/jobs/idrsplit/"; exit 2; }; done
n=$(ls "$F"/*_features.safetensors | wc -l)
[ "$n" -eq 80 ] || { echo "[idrsplit] $n of 80 plate files"; exit 2; }
echo "[idrsplit] 80 plate files; scoring"
$PY -m openmorph.eval.run --run "$RUN" --model "$MODEL" ${MP:+--model-path "$MP"} --bench idr0017 --from-step 1

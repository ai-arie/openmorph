#!/usr/bin/env bash
# Content check for one download set, after its pack jobs have exited 0.
# Usage: scripts/content_pipeline.sh <set> <n_pack_jobs>   e.g. full_ext3 2  (index/thumbnail name: tag)
set -euo pipefail
set_="$1"; n="$2"; tag="${set_#full_}"
cd "$(dirname "$0")/.."
export PYTHONPATH=src
echo "=== $(date -Is) waiting for $n pack jobs of $set_"
until [ "$(ls logs/jobs/${set_}_r*.exit 2>/dev/null | wc -l)" -eq "$n" ]; do sleep 60; done
for e in logs/jobs/${set_}_r*.exit; do [ "$(cat $e)" = 0 ] || { echo "pack job $e failed"; exit 2; }; done
ls shards/originals/$set_/r*/*.partial 2>/dev/null && { echo "partial shards left"; exit 2; }
python -m openmorph.data.tarindex --folders shards/originals/$set_ --out meta/tar_index_$tag.parquet --workers 16
python -m openmorph.data.verify --index meta/tar_index_$tag.parquet --out meta/verify_md5_$tag.parquet --workers 4
python -m openmorph.data.content thumbs --index meta/tar_index_$tag.parquet --set train --name t_$tag --workers 18
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i tools/gpu_run.sh content_match smoke --gpus $i -- \
    python -m openmorph.data.content match --train t_$tag --bench bench --gpu-slice $i/8 > logs/jobs/content_match_${tag}_$i.log 2>&1 &
done
wait
python -m openmorph.data.content_verify --match "match_bench_t_${tag}_*" --train t_$tag \
    --index meta/tar_index_a.parquet meta/tar_index_$tag.parquet --review 0.90 --out meta/content_candidates_$tag.parquet
echo "=== $(date -Is) content pipeline $set_ done"

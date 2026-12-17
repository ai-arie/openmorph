#!/usr/bin/env bash
# D8: benchmarks -> benchmarks/<name>/shard-*.tar (~1 GB each); CSV/PKL kept as single files.
# Resumable: finished shards and complete plain files are skipped. Usage: pack_benchmarks.sh [workers]
set -euo pipefail
W="${1:-192}"
G="python tools/storage_guard.py"
# plain files (metadata CSVs, CELLPHIE.pkl: data only, never unpickled here)
while IFS=$'\t' read -r key size; do
  rel="${key#CHAMMI-75/CHAMMI-75_test/}"; dest="benchmarks/$rel"
  [[ -f "$dest" && $(stat -c %s "$dest") -eq $size ]] && continue
  $G check --need "$size" --inodes 2 --folder benchmarks | grep -q '^OK' || { echo "guard refused $dest"; exit 3; }
  mkdir -p "$(dirname "$dest")"
  aws s3 cp --no-sign-request --only-show-errors "s3://chammi-data/$key" "$dest.partial"
  [[ $(stat -c %s "$dest.partial") -eq $size ]] || { echo "size mismatch $dest"; exit 4; }
  mv "$dest.partial" "$dest"; echo "file $dest ($size bytes)"
done < meta/keys/bench_plain.txt
# image shards; files per shard chosen for ~1 GB from each benchmark's mean file size
for spec in rbc-mc:130008 idr0017:7500 CHAMMI:5000 HPAv23:9000 Jump-CP:20000; do
  name="${spec%%:*}"; n="${spec##*:}"
  echo "=== $(date -Is) packing $name ($n files/shard, $W workers)"
  python tools/pack_shards.py --keys "meta/keys/bench_$name.txt" --source s3://chammi-data/ \
      --out "benchmarks/$name" --files-per-shard "$n" --workers "$W" --wait
done
echo "=== $(date -Is) all benchmarks packed"

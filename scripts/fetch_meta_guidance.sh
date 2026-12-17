#!/usr/bin/env bash
# Step D1+D2: the two metadata CSVs and the guidance zip (never extracted). Guard-checked.
set -euo pipefail
G="python tools/storage_guard.py"
B=s3://chammi-data/CHAMMI-75
get() {  # get <s3 key> <dest rel path> <bytes> <cap folder>
  if [[ -f "$2" && $(stat -c %s "$2") -eq $3 ]]; then echo "skip $2 (complete)"; return; fi
  $G check --need "$3" --inodes 1 --folder "$4" | grep -q '^OK' || { $G check --need "$3" --inodes 1 --folder "$4"; exit 3; }
  mkdir -p "$(dirname "$2")"
  aws s3 cp --no-sign-request --only-show-errors "$B/$1" "$2.partial"
  [[ $(stat -c %s "$2.partial") -eq $3 ]] || { echo "size mismatch $2"; exit 4; }
  mv "$2.partial" "$2"; echo "done $2 ($3 bytes)"
}
get CHAMMI-75_small_metadata.csv meta/CHAMMI-75_small_metadata.csv 628226819 meta
get CHAMMI-75_train_metadata.csv meta/CHAMMI-75_train_metadata.csv 3002348593 meta
get CHAMMI-75_guidance.zip guidance/guidance.zip 44965504056 guidance

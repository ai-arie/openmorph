"""Make exclusion list v2b active (D-027 table, D-030) and write the HPA download list it releases.

1. manifests/exclude_train_overlap_v2_candidate.parquet (scripts/build_exclusion_v2_candidate.py) must
   have 627,016 keys (the count in D-027).
2. The active v1 list is kept as manifests/exclude_train_overlap_v1.parquet.
3. manifests/packed_excluded_v2b.txt = v2b keys that are already in a non-leak shard (D-030: 1,040).
4. v2b becomes manifests/exclude_train_overlap.parquet.
5. manifests/pretrain_keys_full_ext4.txt = keys released by v2b (in v1, not in v2b), minus duplicates
   (exclude_train_duplicates.parquet), minus keys already in a non-leak shard; images kept together,
   ordered stratified by study as select.py does. Packed later into shards/originals/full_ext4/.

Usage: python scripts/activate_exclusion_v2b.py
"""
import glob
import hashlib
import json
import os
import random
import shutil
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "manifests")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from storage_guard import Guard  # noqa: E402

cand = os.path.join(M, "exclude_train_overlap_v2_candidate.parquet")
active = os.path.join(M, "exclude_train_overlap.parquet")
v1copy = os.path.join(M, "exclude_train_overlap_v1.parquet")

v2 = set(pq.read_table(cand, columns=["key"])["key"].to_pylist())
assert len(v2) == 627016, f"candidate has {len(v2):,} keys, D-027 says 627,016"
v1 = set(pq.read_table(active if not os.path.exists(v1copy) else v1copy, columns=["key"])["key"].to_pylist())
assert len(v1) == 1678968, f"v1 has {len(v1):,} keys, D-027 says 1,678,968"

packed = set()
leak = os.path.join(ROOT, "shards", "originals", "leak") + os.sep
for mf in glob.glob(os.path.join(ROOT, "shards", "originals", "**", "manifest.jsonl"), recursive=True):
    if mf.startswith(leak):
        continue
    with open(mf) as f:
        packed.update(json.loads(line)["key"] for line in f if line.strip())
stale = sorted(v2 & packed)
print(f"v2b keys already packed outside leak/: {len(stale):,}")
assert len(stale) <= 1040, "more stale packed keys than D-030 allows"

g = Guard.from_config(os.path.join(ROOT, "configs", "storage.toml"))
g.ensure(need_bytes=6e8, need_inodes=4, folder="manifests")
if not os.path.exists(v1copy):
    shutil.copy2(active, v1copy)
with open(os.path.join(M, "packed_excluded_v2b.txt"), "w") as f:
    f.write("\n".join(stale) + "\n")
tmp = active + ".tmp"
shutil.copy2(cand, tmp)
os.replace(tmp, active)
print(f"active exclusion list = v2b ({len(v2):,} keys), v1 kept as {os.path.relpath(v1copy, ROOT)}")

dups = set(pq.read_table(os.path.join(M, "exclude_train_duplicates.parquet"), columns=["key"])["key"].to_pylist())
rel = (v1 - v2) - dups - packed
inv = pq.read_table(os.path.join(ROOT, "meta", "s3_inventory.parquet"), columns=["key", "size"])
inv = inv.filter(pc.is_in(inv["key"], value_set=__import__("pyarrow").array(sorted(rel))))
size_of = dict(zip(inv["key"].to_pylist(), inv["size"].to_pylist()))
assert len(size_of) == len(rel), "released keys missing from the S3 inventory"
by = {}
for k in rel:
    st = k.split("/")[2]
    img = k.rsplit("/", 1)[1].rsplit("-ch", 1)[0] if st.startswith("hpa") else k
    by.setdefault(st, {}).setdefault(img, []).append(k)
ranked = []
for st in sorted(by):
    ims = sorted(by[st])
    random.Random(f"0-{st}").shuffle(ims)
    ranked += [((j + 0.5) / len(ims), st, j, im) for j, im in enumerate(ims)]
ranked.sort()
out = os.path.join(M, "pretrain_keys_full_ext4.txt")
n = b = 0
with open(out, "w") as f:
    for _, st, _, im in ranked:
        for k in sorted(by[st][im]):
            f.write(f"{k}\t{size_of[k]}\n")
            n += 1
            b += size_of[k]
h = hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]
print(f"{os.path.relpath(out, ROOT)}: {n:,} files, {b / 1e9:.1f} GB, studies "
      f"{ {s: sum(len(v) for v in d.values()) for s, d in by.items()} }, sha256[:16]={h}")

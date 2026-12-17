"""Download list for `s_leak` (D-027, D-030): files of the published small subset that are not
in any packed shard (the overlap-excluded and duplicate files). Written as
manifests/pretrain_keys_small_part3_leak.txt (name ends in _leak.txt: skipped by tests/test_overlap.py;
packed into shards/originals/leak/, never used by any other run). Images are kept adjacent and
grouped by study, as in select.py. Also writes manifests/keys_small_published.txt: every
key of the published small subset (the filter passed to `plan --keys` for s_leak).

Usage: python scripts/build_leak_keys.py
"""
import hashlib
import os
import random

import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = "CHAMMI-75/CHAMMI-75_train/"

t = pcsv.read_csv(os.path.join(ROOT, "meta/CHAMMI-75_small_metadata.csv"), convert_options=pcsv.ConvertOptions(
    include_columns=["experiment.study", "imaging.multi_channel_id", "storage.path"]))
on_disk = set()
for f in ["a", "ext2", "ext3"]:
    on_disk.update(pq.read_table(os.path.join(ROOT, f"meta/tar_index_{f}.parquet"), columns=["key"])["key"].to_pylist())
inv = pq.read_table(os.path.join(ROOT, "meta/s3_inventory.parquet"), columns=["key", "size"])
inv = inv.filter(pc.starts_with(inv["key"], TRAIN))
size_of = dict(zip(inv["key"].to_pylist(), inv["size"].to_pylist()))

allk = []
by = {}
for st, im, p in zip(t["experiment.study"].to_pylist(), t["imaging.multi_channel_id"].to_pylist(),
                     t["storage.path"].to_pylist()):
    k = TRAIN + p.partition("/")[2]
    allk.append(k)
    if k not in on_disk:
        by.setdefault(st, {}).setdefault(im, []).append(k)

out = os.path.join(ROOT, "manifests/pretrain_keys_small_part3_leak.txt")
n = b = 0
with open(out, "w") as f:
    for st in sorted(by):
        ims = sorted(by[st])
        random.Random(f"0-{st}").shuffle(ims)
        sb = sn = 0
        for im in ims:
            for k in sorted(by[st][im]):
                f.write(f"{k}\t{size_of[k]}\n")
                sb += size_of[k]
                sn += 1
        n += sn
        b += sb
        print(f"  {st}: {sn:,} files, {sb / 1e9:.1f} GB")
h = hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]
print(f"{out}: {n:,} files, {b / 1e9:.1f} GB, sha256[:16]={h}")
with open(os.path.join(ROOT, "manifests/keys_small_published.txt"), "w") as f:
    f.write("\n".join(allk) + "\n")
print(f"manifests/keys_small_published.txt: {len(allk):,} keys")

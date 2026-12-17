"""Download list for `s_full_leak` (D-056): every file of the FULL training set (CHAMMI-75_train_metadata.csv,
i.e. MorphEm's "all the training data in the AWS bucket") that is not in any packed shard (overlap-excluded and
duplicate files not yet downloaded). Same layout as scripts/build_leak_keys.py: images adjacent, grouped by study.
Writes manifests/pretrain_keys_full_part5_leak.txt (download list; *_leak.txt, skipped by tests/test_overlap.py,
packed into shards/originals/leak/full/ only) and manifests/keys_full_published_leak.txt (every key of the full
training metadata: the filter passed to `plan --keys` for s_full_leak). Never used by a non-leak run (rule 4).
Usage: python scripts/build_full_leak_keys.py
"""
import glob, hashlib, os, random
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = "CHAMMI-75/CHAMMI-75_train/"
t = pcsv.read_csv(os.path.join(ROOT, "meta/CHAMMI-75_train_metadata.csv"), convert_options=pcsv.ConvertOptions(
    include_columns=["experiment.study", "imaging.multi_channel_id", "storage.path"]))
on_disk = set()
for f in sorted(glob.glob(os.path.join(ROOT, "meta/tar_index_*.parquet"))):
    on_disk.update(pq.read_table(f, columns=["key"])["key"].to_pylist())
inv = pq.read_table(os.path.join(ROOT, "meta/s3_inventory.parquet"), columns=["key", "size"])
inv = inv.filter(pc.starts_with(inv["key"], TRAIN))
size_of = dict(zip(inv["key"].to_pylist(), inv["size"].to_pylist()))
allk, by, not_in_bucket = [], {}, 0
for st, im, p in zip(t["experiment.study"].to_pylist(), t["imaging.multi_channel_id"].to_pylist(),
                     t["storage.path"].to_pylist()):
    k = TRAIN + p.partition("/")[2]
    if k not in size_of:
        not_in_bucket += 1
        continue
    allk.append(k)
    if k not in on_disk:
        by.setdefault(st, {}).setdefault(im, []).append(k)
out = os.path.join(ROOT, "manifests/pretrain_keys_full_part5_leak.txt")
n = b = 0
with open(out, "w") as f:
    for st in sorted(by):
        ims = sorted(by[st])
        random.Random(f"0-{st}").shuffle(ims)
        sb = sn = 0
        for im in ims:
            for k in sorted(by[st][im]):
                f.write(f"{k}\t{size_of[k]}\n")
                sb += size_of[k]; sn += 1
        n += sn; b += sb
        print(f"  {st}: {sn:,} files, {sb / 1e9:.1f} GB")
h = hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]
print(f"{out}: {n:,} files, {b / 1e9:.1f} GB, sha256[:16]={h}")
with open(os.path.join(ROOT, "manifests/keys_full_published_leak.txt"), "w") as f:
    f.write("\n".join(allk) + "\n")
print(f"manifests/keys_full_published_leak.txt: {len(allk):,} keys (metadata rows without a bucket object: {not_in_bucket:,})")

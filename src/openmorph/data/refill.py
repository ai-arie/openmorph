"""Extra keys of the `s_small_refill` arm (D-031 point 4, D-034).

`s_small_refill` = the `s_small_clean` key list + non-twin files of the same studies from the full set, so that
each study has exactly as many files as in `s_leak`. The per-study quota is counted after the D-034 rule:
quota = files of the study in `s_leak` - files of the study in `s_small_clean`.

Pool for a study: its full-set files (CHAMMI-75_train_metadata.csv) that are
  - not in the published small subset (manifests/keys_small_published.txt),
  - in neither exclusion list (overlap v2b, duplicates), and not a copy of an overlap-excluded file (D-034),
  - not UUID-named hpa0018 files (D-031; the few not in the overlap list match CHAMMI-HPA training images),
  - on disk in a non-leak shard (tar indexes a, ext2, ext3, ext4),
  - not of the content (MD5 = single-part ETag, and size) of a file already in the `s_small_clean` list or
    of a file drawn before.
Whole images only: an image (`imaging.multi_channel_id`) is eligible only if all of its files are in the pool.
Images are visited in a random order (seed 0) and added while they fit the remaining quota; it stops when the
quota is met exactly or no image fits. Shortfalls are reported, not filled from other studies.

Writes manifests/refill_extra_keys.txt (key<TAB>size) and staging/runs/s_small_refill_extra.json (counts,
hashes). Then build the plan:
    python -m openmorph.data.plan --run s_small_refill --keep-duplicates \
        --index meta/tar_index_a.parquet meta/tar_index_ext2.parquet meta/tar_index_ext3.parquet \
                meta/tar_index_ext4.parquet meta/tar_index_dups.parquet \
        --keys manifests/keys_small_published.txt manifests/refill_extra_keys.txt

Usage: python -m openmorph.data.refill [--seed 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
INDEXES = ["meta/tar_index_a.parquet", "meta/tar_index_ext2.parquet", "meta/tar_index_ext3.parquet",
           "meta/tar_index_ext4.parquet"]
OVERLAP = "manifests/exclude_train_overlap.parquet"
DUPS = "manifests/exclude_train_duplicates.parquet"
UUID_RE = r"/hpa0018/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}-"


def p(rel):
    return os.path.join(ROOT, rel)


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def study_counts(path):
    k = pd.read_csv(path, sep="\t", header=None, usecols=[0], names=["key"]).key
    return k, k.str.split("/").str[2].value_counts()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="manifests/refill_extra_keys.txt")
    a = ap.parse_args(argv)
    t0 = time.time()

    _, n_leak = study_counts(p("manifests/pretrain_keys_s_leak.txt"))
    clean_keys, n_clean = study_counts(p("manifests/pretrain_keys_s_small_clean.txt"))
    quota = n_leak.sub(n_clean, fill_value=0).astype(int)
    if (quota < 0).any():
        raise SystemExit(f"a study has more files in s_small_clean than in s_leak: {quota[quota < 0].to_dict()}")
    quota = quota[quota > 0]
    print(f"[refill] quotas: {quota.to_dict()} (total {quota.sum():,})", flush=True)

    md = pd.read_csv(p("meta/CHAMMI-75_train_metadata.csv"),
                     usecols=["experiment.study", "imaging.multi_channel_id", "storage.path"], dtype=str)
    md = md[md["experiment.study"].isin(set(quota.index))]
    md["key"] = "CHAMMI-75/" + md["storage.path"]
    md = md.rename(columns={"experiment.study": "study", "imaging.multi_channel_id": "image"})[["study", "image", "key"]]
    assert not md.key.duplicated().any(), "a key appears twice in the train metadata"
    print(f"[refill] metadata: {len(md):,} files, {md.image.nunique():,} images in {len(quota)} studies", flush=True)

    small = set(pd.read_csv(p("manifests/keys_small_published.txt"), sep="\t", header=None, usecols=[0]).iloc[:, 0])
    ov = set(pq.read_table(p(OVERLAP), columns=["key"])["key"].to_pylist())
    dups = set(pq.read_table(p(DUPS), columns=["key"])["key"].to_pylist())
    inv = pq.read_table(p("meta/s3_inventory_etag.parquet"), columns=["key", "size", "etag"]).to_pandas()
    single = inv[~inv.etag.str.contains("-")]
    bad = single[single.key.isin(ov)][["etag", "size"]].drop_duplicates()
    copies = set(single.merge(bad, on=["etag", "size"]).key) - ov
    idx = pd.concat([pq.read_table(p(f), columns=["key", "shard"]).to_pandas() for f in INDEXES], ignore_index=True)
    idx = idx[~idx["shard"].astype(str).str.startswith("shards/originals/leak/")]
    on_disk = set(idx.key)

    uuid = md.key.str.contains(UUID_RE, regex=True)
    # UUID-named hpa0018 images matched to a CHAMMI-HPA *training* image are not in the overlap list (v2b keeps
    # them); D-031 still never draws a UUID-named image
    n_uuid_kept = int((uuid & ~md.key.isin(ov)).sum())
    print(f"[refill] UUID-named hpa0018 files not in the overlap list (never drawn): {n_uuid_kept:,}", flush=True)
    md["ok"] = (~md.key.isin(small) & ~md.key.isin(ov) & ~md.key.isin(dups) & ~md.key.isin(copies) & ~uuid
                & md.key.isin(on_disk))
    md = md.merge(inv[["key", "size", "etag"]], on="key", how="left")
    md["ok"] &= md["size"].notna()
    seen = set(zip(inv[inv.key.isin(set(clean_keys))].etag, inv[inv.key.isin(set(clean_keys))]["size"]))
    md["ok"] &= ~pd.Series(list(zip(md.etag, md["size"])), index=md.index).isin(seen)

    full_img = md.groupby("image").ok.all()
    elig = md[md.image.isin(set(full_img[full_img].index))]
    rng = np.random.default_rng(a.seed)
    out_rows, report = [], {}
    for study in sorted(quota.index):
        q = int(quota[study])
        s = elig[elig.study == study]
        imgs = s.groupby("image", sort=True).size()
        order = imgs.index.to_numpy()[rng.permutation(len(imgs))]
        files_by_img = s.groupby("image")
        got, taken = 0, []
        for im in order:
            if got == q:
                break
            n = int(imgs[im])
            if got + n > q:
                continue
            f = files_by_img.get_group(im)
            pairs = set(zip(f.etag, f["size"]))
            if pairs & seen or len(pairs) < len(f):
                continue  # content already in the list (or the same content twice inside this image)
            seen |= pairs
            taken.append(f)
            got += n
        sel = pd.concat(taken) if taken else s.iloc[:0]
        out_rows.append(sel)
        report[study] = {"quota_files": q, "drawn_files": got, "drawn_images": int(sel.image.nunique()),
                         "shortfall_files": q - got, "pool_images": int(len(imgs)), "pool_files": int(imgs.sum()),
                         "pool_files_any": int(md[(md.study == study) & md.ok].shape[0])}
        print(f"[refill] {study}: quota {q:,}, drawn {got:,} files / {sel.image.nunique():,} images "
              f"(pool {len(imgs):,} whole images, {imgs.sum():,} files), shortfall {q - got:,}", flush=True)

    sel = pd.concat(out_rows).sort_values("key")
    assert not sel.key.isin(ov).any() and not sel.key.isin(dups).any() and not sel.key.isin(small).any()
    assert not sel.key.duplicated().any()
    sys.path.insert(0, p("tools"))
    from storage_guard import Guard
    Guard.from_config(p("configs/storage.toml")).ensure(need_bytes=50e6, need_inodes=2, folder="manifests")
    with open(p(a.out), "w") as f:
        for k, s in zip(sel.key, sel["size"].astype(np.int64)):
            f.write(f"{k}\t{s}\n")
    meta = {"out": a.out, "out_sha16": sha16(p(a.out)), "seed": a.seed, "files": int(len(sel)),
            "by_study": report, "inputs": {x: sha16(p(x)) for x in
                                           ["manifests/pretrain_keys_s_leak.txt", "manifests/pretrain_keys_s_small_clean.txt",
                                            "manifests/keys_small_published.txt", OVERLAP, DUPS]},
            "uuid_files_not_in_overlap_never_drawn": n_uuid_kept, "tar_indexes": INDEXES, "seconds": round(time.time() - t0)}
    Guard.from_config(p("configs/storage.toml")).ensure(need_bytes=1e6, need_inodes=1, folder="staging")
    with open(p("staging/runs/s_small_refill_extra.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[refill] wrote {a.out}: {len(sel):,} files, sha16 {meta['out_sha16']} ({meta['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()

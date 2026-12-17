"""Build a run's data plan: which files it trains on, where they are, and their cell centres.

The plan is the *only* thing the training loader reads (D-024): the union of the given tar
indexes, restricted to the given key lists (optional), minus the exclusion lists, optionally
sub-sampled (pilot). Writes
    manifests/pretrain_keys_<run>.txt      the run's final key list (checked by tests/test_overlap.py)
    staging/runs/<run>/index.npy           per file: shard id, offset, size, study id, centroid start, count
    staging/runs/<run>/xy.npy              all centroids of the run, uint16 (x, y)
    staging/runs/<run>/shards.txt, studies.txt, plan.json (hashes, counts)

Centroids come from guidance/centroids/*.parquet (converted from CHAMMI-75_guidance.zip).
Rule from G-bug (DECISIONS): for files that carry `sizes` (Cellpose studies), entry 0 is the
background region and is dropped.

Usage
    python -m openmorph.data.plan --run s_clean --index meta/tar_index_a.parquet meta/tar_index_b.parquet
    python -m openmorph.data.plan --run pilot_s --index meta/tar_index_a.parquet --sample-frac 0.01
    python -m openmorph.data.plan --run s_leak --index ... --keys manifests/keys_small_published.txt --leak

--keep-duplicates (D-031): apply only the overlap exclusion list, not the duplicates list. Allowed only for
the matched small-subset arms (run names starting with "s_small_"), so that they differ from `s_leak` in one
factor; tests/test_overlap.py then checks that no file of the run has the MD5 of an overlap-excluded file.

--leak (D-027, D-030): skip the exclusion lists. Allowed only for a run whose name ends in "_leak", so its
key list is manifests/pretrain_keys_<run>.txt = *_leak.txt (skipped by tests/test_overlap.py). Such a run is
never released (project rule 4).

--extra-index (D-063): tar indexes of files that are not CHAMMI-75 training files (the CHAMMI benchmark's own train
split, keys CHAMMI-train/...), appended after all filters as pseudo-study `chammi_train` without centroids. Allowed
only for runs whose name contains "chtrain" (diagnostics, never released). The bucket part of the run stays in
manifests/pretrain_keys_<run>.txt (checked by tests/test_overlap.py as usual); the extra keys go to
manifests/extra_keys_<run>.txt.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
EXCL = ["manifests/exclude_train_overlap.parquet", "manifests/exclude_train_duplicates.parquet"]
INDEX_DTYPE = np.dtype([("shard", "<i4"), ("offset", "<i8"), ("size", "<i4"), ("study", "<i2"),
                        ("cstart", "<i8"), ("ccount", "<i4")])


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def guard(nbytes, inodes, folder):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=nbytes, need_inodes=inodes, folder=folder)


def build(run, index_files, key_lists=(), sample_frac=None, seed=0, log=print, leak=False, keep_duplicates=False,
          keep_background_centroid=False, extra_index_files=()):
    if extra_index_files and "chtrain" not in run:
        raise SystemExit("--extra-index is only allowed for diagnostic runs named *chtrain* (D-063)")
    if leak and not run.endswith("_leak"):
        raise SystemExit("--leak is only allowed for a run named *_leak (project rule 4)")
    if keep_duplicates and not run.startswith("s_small_"):
        raise SystemExit("--keep-duplicates is only allowed for the matched small-subset arms s_small_* (D-031)")
    excl = [] if leak else (EXCL[:1] if keep_duplicates else EXCL)
    t0 = time.time()
    idx = pd.concat([pq.read_table(os.path.join(ROOT, f)).to_pandas() for f in index_files], ignore_index=True)
    idx["shard"] = idx["shard"].astype(str)
    idx = idx[idx.key.str.startswith("CHAMMI-75/CHAMMI-75_train/")]
    n0 = len(idx)
    assert not idx.key.duplicated().any(), "a key is in more than one shard"
    if not leak and idx["shard"].str.startswith("shards/originals/leak/").any():
        raise SystemExit("a non-leak run must not read shards under shards/originals/leak/ (D-030)")
    if key_lists:
        keep = set()
        for p in key_lists:
            with open(os.path.join(ROOT, p)) as f:
                keep.update(line.split("\t", 1)[0].strip() for line in f)
        idx = idx[idx.key.isin(keep)]
    for p in excl:
        drop = set(pq.read_table(os.path.join(ROOT, p), columns=["key"])["key"].to_pylist())
        idx = idx[~idx.key.isin(drop)]
    n_copies = 0
    if not leak:
        # D-034: a file with the content (single-part ETag = MD5, and size) of an overlap-excluded file is
        # excluded too (e.g. hpa0018 images stored under a UUID name and under a readable name)
        ov = set(pq.read_table(os.path.join(ROOT, EXCL[0]), columns=["key"])["key"].to_pylist())
        inv = pq.read_table(os.path.join(ROOT, "meta", "s3_inventory_etag.parquet"), columns=["key", "size", "etag"]).to_pandas()
        inv = inv[~inv.etag.str.contains("-")]
        bad = inv[inv.key.isin(ov)][["etag", "size"]].drop_duplicates()
        copies = set(inv.merge(bad, on=["etag", "size"]).key) - ov
        n0c = len(idx)
        idx = idx[~idx.key.isin(copies)]
        n_copies = n0c - len(idx)
        log(f"[plan] {run}: dropped {n_copies:,} files with the content of an overlap-excluded file (D-034)")
    lic = pd.read_csv(os.path.join(ROOT, "manifests", "licenses.csv"))
    idx["study_name"] = idx.key.str.split("/").str[2]
    idx = idx[idx.study_name.isin(set(lic.study))]
    if sample_frac:
        idx = idx.sample(frac=sample_frac, random_state=seed)
    idx = idx.sort_values("key").reset_index(drop=True)
    n_base = len(idx)
    if extra_index_files:
        ex = pd.concat([pq.read_table(os.path.join(ROOT, f)).to_pandas() for f in extra_index_files], ignore_index=True)
        ex["shard"] = ex["shard"].astype(str)
        assert ex.key.str.startswith("CHAMMI-train/").all() and not ex.key.duplicated().any()
        ex["study_name"] = "chammi_train"
        idx = pd.concat([idx, ex.sort_values("key")], ignore_index=True)
        log(f"[plan] {run}: + {len(ex):,} extra files (pseudo-study chammi_train, D-063)")
    log(f"[plan] {run}: {len(idx):,} files of {n0:,} indexed, {idx.study_name.nunique()} studies ({time.time() - t0:.0f} s)")

    # centroids
    want = pd.Series(np.arange(len(idx)), index=idx.key)
    cstart = np.full(len(idx), -1, np.int64)
    ccount = np.zeros(len(idx), np.int32)
    xs, total = [], 0
    for f in sorted(glob.glob(os.path.join(ROOT, "guidance", "centroids", "*.parquet"))):
        t = pq.read_table(f, columns=["key", "x", "y", "sizes"])
        keys = t["key"].to_numpy(zero_copy_only=False)
        pos = want.reindex(keys).to_numpy()
        hit = ~np.isnan(pos)
        if not hit.any():
            continue
        t = t.filter(pa_mask(hit))
        pos = pos[hit].astype(np.int64)
        x = t["x"].combine_chunks()
        y = t["y"].combine_chunks()
        has_sizes = (pc.list_value_length(t["sizes"].combine_chunks()).fill_null(0).to_numpy(zero_copy_only=False) > 0)
        off = x.offsets.to_numpy()
        xv = x.values.to_numpy(zero_copy_only=False)
        yv = y.values.to_numpy(zero_copy_only=False)
        # drop the background entry 0 (G-bug); --keep-background-centroid keeps it, as MorphEm trained (D-036)
        start = off[:-1] + (0 if keep_background_centroid else has_sizes.astype(np.int64))
        cnt = np.maximum(off[1:] - start, 0)
        sel = np.repeat(start, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        xy = np.stack([np.clip(np.rint(xv[sel]), 0, 65535), np.clip(np.rint(yv[sel]), 0, 65535)], 1).astype(np.uint16)
        cstart[pos] = total + np.cumsum(cnt) - cnt
        ccount[pos] = cnt
        total += len(xy)
        xs.append(xy)
        log(f"[plan]   {os.path.basename(f)}: {hit.sum():,} files with centroids, {total:,} centroids so far")
    xy = np.concatenate(xs) if xs else np.zeros((0, 2), np.uint16)

    shards = sorted(idx["shard"].unique())
    studies = sorted(idx.study_name.unique())
    rec = np.zeros(len(idx), INDEX_DTYPE)
    rec["shard"] = pd.Categorical(idx["shard"], categories=shards).codes
    rec["offset"] = idx["offset"].to_numpy()
    rec["size"] = idx["size"].to_numpy()
    rec["study"] = pd.Categorical(idx.study_name, categories=studies).codes
    rec["cstart"] = cstart
    rec["ccount"] = ccount

    out = os.path.join(ROOT, "staging", "runs", run)
    guard(rec.nbytes + xy.nbytes + 50e6, 6, "staging")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "index.npy"), rec)
    np.save(os.path.join(out, "xy.npy"), xy)
    with open(os.path.join(out, "shards.txt"), "w") as f:
        f.write("\n".join(shards) + "\n")
    with open(os.path.join(out, "studies.txt"), "w") as f:
        f.write("\n".join(studies) + "\n")
    keys_path = os.path.join(ROOT, "manifests", f"pretrain_keys_{run}.txt")
    with open(keys_path, "w") as f:
        for k, s in zip(idx.key[:n_base], idx["size"][:n_base]):
            f.write(f"{k}\t{s}\n")
    extra_path = None
    if extra_index_files:
        extra_path = os.path.join(ROOT, "manifests", f"extra_keys_{run}.txt")
        with open(extra_path, "w") as f:
            for k, s in zip(idx.key[n_base:], idx["size"][n_base:]):
                f.write(f"{k}\t{s}\n")
    no_c = idx.study_name[ccount == 0].value_counts()
    meta = {"run": run, "files": int(len(idx)), "bytes": int(idx["size"].sum()), "studies": len(studies),
            "centroids": int(total), "files_without_centroids": int((ccount == 0).sum()),
            "files_without_centroids_by_study": {k: int(v) for k, v in no_c.items()},
            "key_list": os.path.relpath(keys_path, ROOT), "key_list_sha16": sha16(keys_path),
            "exclusions": {p: sha16(os.path.join(ROOT, p)) for p in excl}, "leak": bool(leak),
            "keep_duplicates": bool(keep_duplicates), "dropped_copies_of_excluded": int(n_copies),
            "keep_background_centroid": bool(keep_background_centroid),
            "base_files": int(n_base), "extra_tar_indexes": list(extra_index_files),
            "extra_key_list": os.path.relpath(extra_path, ROOT) if extra_path else None,
            "extra_key_list_sha16": sha16(extra_path) if extra_path else None,
            "tar_indexes": list(index_files), "key_lists_in": list(key_lists), "sample_frac": sample_frac, "seed": seed}
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"[plan] wrote {out}: {len(idx):,} files, {total:,} centroids, {meta['files_without_centroids']:,} files without "
        f"centroids, key list sha16 {meta['key_list_sha16']} ({time.time() - t0:.0f} s)")
    return meta


def pa_mask(hit):
    import pyarrow as pa
    return pa.array(hit)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--index", nargs="+", required=True)
    p.add_argument("--keys", nargs="*", default=[])
    p.add_argument("--sample-frac", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--leak", action="store_true", help="skip the exclusion lists (runs named *_leak only)")
    p.add_argument("--keep-duplicates", action="store_true", help="skip the duplicates list (runs named s_small_* only, D-031)")
    p.add_argument("--keep-background-centroid", action="store_true", help="keep guidance entry 0 (MorphEm-exact, D-036)")
    p.add_argument("--extra-index", nargs="*", default=[], help="non-CHAMMI-75 files (runs named *chtrain* only, D-063)")
    a = p.parse_args(argv)
    build(a.run, a.index, a.keys, a.sample_frac, a.seed, leak=a.leak, keep_duplicates=a.keep_duplicates,
          keep_background_centroid=a.keep_background_centroid, extra_index_files=a.extra_index)


if __name__ == "__main__":
    main()

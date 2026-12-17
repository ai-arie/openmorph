"""Verify packed shards against the S3 inventory: MD5 of every member's bytes == S3 ETag.

The duplicate list and the exact-copy check rely on S3 ETags (MD5 for single-part uploads).
This recomputes the MD5 from the bytes actually stored in our tar shards, so the checks hold
for the data we train on, not only for S3's metadata. Multipart ETags (containing "-") cannot
be compared and are counted separately.

    python -m openmorph.data.verify --index meta/tar_index_a.parquet --out meta/verify_md5_a.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def _md5(args):
    shard, rows = args
    out = []
    fd = os.open(os.path.join(ROOT, shard), os.O_RDONLY)
    try:
        for key, off, size in rows:
            out.append((key, hashlib.md5(os.pread(fd, size, off)).hexdigest()))
    finally:
        os.close(fd)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    idx = pd.concat([pq.read_table(os.path.join(ROOT, f)).to_pandas() for f in a.index], ignore_index=True)
    idx["shard"] = idx["shard"].astype(str)
    idx = idx.sort_values(["shard", "offset"])
    tasks = [(s, list(zip(g.key, g.offset, g["size"]))) for s, g in idx.groupby("shard", sort=False)]
    t0, res = time.time(), []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_md5, tasks)):
            res += r
            if (i + 1) % 200 == 0:
                print(f"[verify] {i + 1}/{len(tasks)} shards, {len(res):,} files, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(res, columns=["key", "md5"])
    inv = pq.read_table(os.path.join(ROOT, "meta", "s3_inventory_etag.parquet"), columns=["key", "etag"]).to_pandas()
    d = d.merge(inv, on="key", how="left")
    d["status"] = "ok"
    d.loc[d.etag.isna(), "status"] = "not_in_inventory"
    d.loc[d.etag.fillna("").str.contains("-"), "status"] = "multipart_etag"
    d.loc[(d.status == "ok") & (d.md5 != d.etag), "status"] = "MISMATCH"
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=len(d) * 120, need_inodes=1, folder="meta")
    pq.write_table(pa.Table.from_pandas(d[["key", "md5", "status"]], preserve_index=False), os.path.join(ROOT, a.out))
    print(f"[verify] {len(d):,} files in {time.time() - t0:.0f} s: {d.status.value_counts().to_dict()}", flush=True)
    return 1 if (d.status == "MISMATCH").any() else 0


if __name__ == "__main__":
    sys.exit(main())

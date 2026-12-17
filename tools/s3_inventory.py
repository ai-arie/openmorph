#!/usr/bin/env python3
"""List every object under an S3 prefix (anonymous) with its size, into ONE Parquet file.

Lists sub-folders in parallel (one paginator per top-level folder below each prefix),
so 8M objects take minutes, not hours. Writes nothing but the output file (+ progress
lines on stdout). Calls the storage guard before writing.

Usage
    python tools/s3_inventory.py --bucket chammi-data \
        --prefix CHAMMI-75/CHAMMI-75_train/ --prefix CHAMMI-75/CHAMMI-75_test/ \
        --out meta/s3_inventory.parquet --workers 32
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore import UNSIGNED
from botocore.config import Config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from storage_guard import Guard  # noqa: E402

CFG = Config(signature_version=UNSIGNED, region_name="us-west-2",
             retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=64)


def subprefixes(s3, bucket, prefix):
    """Top-level 'folders' directly below prefix, plus objects sitting directly in it."""
    subs, direct = [], []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        subs += [p["Prefix"] for p in page.get("CommonPrefixes", [])]
        direct += [(o["Key"], o["Size"], o.get("ETag", "").strip('"')) for o in page.get("Contents", [])]
    return subs, direct


def list_all(bucket, prefix):
    s3 = boto3.client("s3", config=CFG)
    keys, sizes, etags = [], [], []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            keys.append(o["Key"])
            sizes.append(o["Size"])
            etags.append(o.get("ETag", "").strip('"'))
    return prefix, keys, sizes, etags


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", action="append", required=True)
    p.add_argument("--out", required=True, help="relative to project root")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--config", default="configs/storage.toml")
    p.add_argument("--etag", action="store_true", help="also store the ETag (MD5 of the file for single-part uploads)")
    a = p.parse_args(argv)

    guard = Guard.from_config(a.config)
    out = a.out if os.path.isabs(a.out) else os.path.join(guard.root, a.out)
    folder = os.path.relpath(out, guard.root).split(os.sep)[0]

    s3 = boto3.client("s3", config=CFG)
    jobs, keys, sizes, etags = [], [], [], []
    for pre in a.prefix:
        subs, direct = subprefixes(s3, a.bucket, pre)
        jobs += subs
        keys += [k for k, _, _ in direct]
        sizes += [s for _, s, _ in direct]
        etags += [e for _, _, e in direct]
    print(f"[inventory] {len(jobs)} sub-folders to list", flush=True)

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for n, (pre, k, s, e) in enumerate(pool.map(lambda x: list_all(a.bucket, x), jobs), 1):
            keys += k
            sizes += s
            etags += e
            print(f"[inventory] {n}/{len(jobs)} {pre}: {len(k):,} objects, {sum(s) / 1e9:.1f} GB "
                  f"(total {len(keys):,}, {time.time() - t0:.0f}s)", flush=True)

    cols = {"key": keys, "size": pa.array(sizes, pa.int64())}
    if a.etag:
        cols["etag"] = etags
    table = pa.table(cols)
    guard.ensure(need_bytes=len(keys) * 40 + 1e7, need_inodes=1, folder=folder)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(table, out + ".partial", compression="zstd")
    os.replace(out + ".partial", out)
    print(f"[inventory] wrote {out}: {len(keys):,} objects, {sum(sizes) / 1e12:.3f} TB", flush=True)


if __name__ == "__main__":
    sys.exit(main())

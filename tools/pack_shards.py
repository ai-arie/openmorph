#!/usr/bin/env python3
"""Pack many small objects (S3 keys or local files) into ~1 GB tar shards.

Inode-safe by design:
  * objects are downloaded into memory and written straight into the tar;
    no per-object temporary file is ever created
  * a shard is written as <name>.tar.partial and renamed when complete
    (one inode per shard), so a crash never leaves half-shards that look finished
  * one append-only manifest.jsonl per output folder records every member
  * the storage guard is consulted before every shard

Resumable: shard i always holds the same keys (the key list is chunked in order),
and finished shards are skipped on a re-run.

Usage
    python tools/pack_shards.py --keys manifests/small_train_keys.txt \
        --source s3://chammi-data/ --out shards/originals/small \
        --files-per-shard 1600 --workers 48

    # local test source
    python tools/pack_shards.py --keys keys.txt --source file:///data/pngs --out shards/test

The keys file has one key per line (relative to --source). Lines may carry a
tab-separated size in bytes, which improves the storage check.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from storage_guard import Guard, StorageBudgetExceeded  # noqa: E402


# ---------------------------------------------------------------- sources
class LocalSource:
    def __init__(self, base):
        self.base = base

    def get(self, key: str) -> bytes:
        with open(os.path.join(self.base, key), "rb") as f:
            return f.read()


class S3Source:
    def __init__(self, url: str):
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        bucket_prefix = url[len("s3://"):]
        self.bucket, _, self.prefix = bucket_prefix.partition("/")
        self._local = threading.local()
        self._cfg = Config(signature_version=UNSIGNED, retries={"max_attempts": 10, "mode": "adaptive"},
                           max_pool_connections=128, region_name=os.environ.get("AWS_REGION", "us-west-2"))
        self._boto3 = boto3

    def _client(self):
        if not hasattr(self._local, "c"):
            self._local.c = self._boto3.client("s3", config=self._cfg)
        return self._local.c

    def get(self, key: str) -> bytes:
        return self._client().get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()


class TarIndexSource:
    """Members of already-packed shards, read by byte offset from a tar index Parquet
    (openmorph.data.tarindex: key, shard, offset, size). No extraction, no download (D-031: the
    duplicates of the small subset exist only in shards/originals/leak/ and are copied out once)."""

    def __init__(self, index_path: str):
        import pyarrow.parquet as pq
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        t = pq.read_table(index_path if os.path.isabs(index_path) else os.path.join(root, index_path)).to_pydict()
        self.loc = {k: (os.path.join(root, s), o, n) for k, s, o, n in zip(t["key"], t["shard"], t["offset"], t["size"])}

    def get(self, key: str) -> bytes:
        if key not in self.loc:
            raise FileNotFoundError(key)
        path, off, n = self.loc[key]
        fd = os.open(path, os.O_RDONLY)
        try:
            data = os.pread(fd, n, off)
        finally:
            os.close(fd)
        if len(data) != n:
            raise IOError(f"short read of {key} from {path}")
        return data


def make_source(url: str):
    if url.startswith("s3://"):
        return S3Source(url)
    if url.startswith("tarindex://"):
        return TarIndexSource(url[len("tarindex://"):])
    if url.startswith("file://"):
        return LocalSource(url[len("file://"):])
    return LocalSource(url)


def fetch(source, key: str, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            return source.get(key)
        except FileNotFoundError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(30, 2 ** attempt + random.random()))


# ---------------------------------------------------------------- helpers
def member_name(key: str) -> str:
    """Tar member name: the key with '/' kept (tar handles paths; no files are created)."""
    return key.lstrip("/")


def read_keys(path):
    keys, sizes = [], []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            k, _, s = line.partition("\t")
            keys.append(k)
            sizes.append(int(s) if s.strip().isdigit() else None)
    return keys, sizes


def shard_done(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with tarfile.open(path) as t:
            return "__index__.json" in t.getnames()
    except tarfile.TarError:
        return False


def write_shard(source, keys, out_path, workers, index_extra=None):
    """Download keys in parallel (bounded in-flight), write in key order into one tar."""
    partial = out_path + ".partial"
    index = []
    with open(partial, "wb") as raw, tarfile.open(fileobj=raw, mode="w") as tar, \
            cf.ThreadPoolExecutor(max_workers=workers) as pool:
        window = workers * 2
        futures = {}
        it = iter(enumerate(keys))
        for _ in range(window):
            nxt = next(it, None)
            if nxt is None:
                break
            futures[nxt[0]] = pool.submit(fetch, source, nxt[1])
        for i, key in enumerate(keys):
            data = futures.pop(i).result()
            nxt = next(it, None)
            if nxt is not None:
                futures[nxt[0]] = pool.submit(fetch, source, nxt[1])
            info = tarfile.TarInfo(member_name(key))
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
            index.append({"key": key, "bytes": len(data), "sha1": hashlib.sha1(data).hexdigest()})
        payload = json.dumps({"members": index, **(index_extra or {})}).encode()
        info = tarfile.TarInfo("__index__.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    os.replace(partial, out_path)
    return index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keys", required=True)
    p.add_argument("--source", required=True, help="s3://bucket/prefix/ or file:///dir")
    p.add_argument("--out", required=True, help="output folder (relative to project root or absolute)")
    p.add_argument("--files-per-shard", type=int, default=1600)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--mean-bytes", type=float, default=6.0e5, help="size guess when keys carry no size")
    p.add_argument("--config", default="configs/storage.toml")
    p.add_argument("--root", default=None)
    p.add_argument("--shard-range", default=None, help="e.g. 0:500, to split work across nodes")
    p.add_argument("--wait", action="store_true", help="pause (not fail) when the storage guard refuses")
    a = p.parse_args(argv)

    guard = Guard.from_config(a.config, root=a.root)
    out_dir = a.out if os.path.isabs(a.out) else os.path.join(guard.root, a.out)
    folder = os.path.relpath(out_dir, guard.root).replace(os.sep, "/")
    cap_folder = next((c for c in sorted(guard.caps, key=len, reverse=True)
                       if folder == c or folder.startswith(c + "/")), folder)
    os.makedirs(out_dir, exist_ok=True)

    keys, sizes = read_keys(a.keys)
    n = a.files_per_shard
    chunks = [(i, keys[i * n:(i + 1) * n], sizes[i * n:(i + 1) * n]) for i in range((len(keys) + n - 1) // n)]
    if a.shard_range:
        lo, hi = (int(x) for x in a.shard_range.split(":"))
        chunks = [c for c in chunks if lo <= c[0] < hi]
    source = make_source(a.source)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    done = skipped = 0
    total_bytes = 0
    t0 = time.time()
    for i, ks, ss in chunks:
        path = os.path.join(out_dir, f"shard-{i:06d}.tar")
        if shard_done(path):
            skipped += 1
            continue
        need = sum(s if s is not None else a.mean_bytes for s in ss) * 1.05 + 1e6
        try:
            if a.wait:
                guard.wait_until_ok(need_bytes=need, need_inodes=2, folder=cap_folder)
            else:
                guard.ensure(need_bytes=need, need_inodes=2, folder=cap_folder)
        except StorageBudgetExceeded as e:
            print(f"[pack_shards] stopped before shard {i}: {e}", file=sys.stderr)
            return 3
        index = write_shard(source, ks, path, a.workers, {"shard": i})
        written = os.path.getsize(path)
        guard.note_written(written, 1, cap_folder)
        with open(manifest, "a") as f:
            for rec in index:
                f.write(json.dumps({"shard": i, **rec}) + "\n")
        done += 1
        total_bytes += sum(r["bytes"] for r in index)
        rate = total_bytes / max(1e-9, time.time() - t0) / 1e6
        print(f"[pack_shards] shard {i}: {len(ks)} files, {written / 1e9:.2f} GB "
              f"({done} new, {skipped} skipped, {rate:.1f} MB/s since start)")
    print(f"[pack_shards] finished: {done} new shards, {skipped} already done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

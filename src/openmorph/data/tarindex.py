"""Byte-offset index of tar shards, for random access without extracting anything.

For every member of every complete shard (`*.tar`, never `*.partial`) records
    key, shard (path relative to the project root), offset (start of the file data), size
so a reader can `os.pread(fd, size, offset)` one PNG straight out of the tar. Reads only
the 512-byte tar headers (tarfile seeks past the data), so indexing a 1.4 GB shard takes
well under a second. The `__index__.json` member is skipped.

Usage
    python -m openmorph.data.tarindex --folders shards/originals benchmarks --out meta/tar_index.parquet
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def index_one(path: str):
    keys, offs, sizes = [], [], []
    with tarfile.open(path, "r:") as t:
        for m in t:
            if m.isfile() and m.name != "__index__.json":
                keys.append(m.name)
                offs.append(m.offset_data)
                sizes.append(m.size)
    return os.path.relpath(path, ROOT), keys, offs, sizes


def build(folders, workers=16, log=print):
    shards = sorted(p for f in folders for p in glob.glob(os.path.join(ROOT, f, "**", "*.tar"), recursive=True))
    log(f"[tarindex] {len(shards)} shards")
    cols = {"key": [], "shard": [], "offset": [], "size": []}
    with ProcessPoolExecutor(workers) as ex:
        for i, (rel, keys, offs, sizes) in enumerate(ex.map(index_one, shards, chunksize=4)):
            cols["key"] += keys
            cols["shard"] += [rel] * len(keys)
            cols["offset"] += offs
            cols["size"] += sizes
            if (i + 1) % 500 == 0:
                log(f"[tarindex] {i + 1}/{len(shards)} shards, {len(cols['key']):,} members")
    return pa.table({"key": cols["key"], "shard": pa.array(cols["shard"]).dictionary_encode(),
                     "offset": pa.array(cols["offset"], pa.int64()), "size": pa.array(cols["size"], pa.int64())})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folders", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args(argv)
    t = build(a.folders, a.workers)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=t.nbytes, need_inodes=1, folder="meta")
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    pq.write_table(t, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"[tarindex] wrote {out}: {t.num_rows:,} members")


if __name__ == "__main__":
    main()

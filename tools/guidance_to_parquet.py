#!/usr/bin/env python3
"""Convert CHAMMI-75 cell centroids from the guidance zip into a few Parquet files.

The zip (CHAMMI-75_guidance.zip, ~45 GB) holds ~7.7M tiny .safetensors files.
NEVER extract it: that would create 7.7M inodes. It is stored uncompressed, so
this tool reads every entry in place with Python's zipfile and writes one row
per channel file:

    entry   zip member name
    key     the matching PNG key (see --strip-prefix / --png-prefix)
    study   first path component after the prefix
    n       number of centroids
    x, y    list<float32> centroid coordinates (from tensor "data", N x 2)
    sizes   list<float32> cell areas, when present (Cellpose studies), else null

Output: <out>/part-00000.parquet ... (one file per --rows-per-part rows).

Modes
    convert   write the Parquet parts (resumable per part)
    check     read a random sample and print diagnostics for the suspected
              background-centroid bug (cell 0 = background, last cell dropped)

Needs: numpy, pyarrow. Memory: listing 7.7M zip entries needs a few GB of RAM.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import zipfile

import numpy as np

DTYPES = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I8": np.int8, "U8": np.uint8,
          "I16": np.int16, "U16": np.uint16, "I32": np.int32, "U32": np.uint32, "I64": np.int64,
          "U64": np.uint64, "BOOL": np.bool_}


def load_safetensors(buf: bytes) -> dict:
    """Minimal safetensors reader (format: u64 header length, JSON header, raw data)."""
    (hlen,) = struct.unpack("<Q", buf[:8])
    header = json.loads(buf[8:8 + hlen])
    base = 8 + hlen
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        arr = np.frombuffer(buf[base + a:base + b], dtype=DTYPES[meta["dtype"]])
        out[name] = arr.reshape(meta["shape"]) if meta["shape"] else arr
    return out


def entry_to_key(entry: str, strip_prefix: str, png_prefix: str) -> str:
    rel = entry[len(strip_prefix):] if entry.startswith(strip_prefix) else entry
    if rel.endswith(".safetensors"):
        rel = rel[: -len(".safetensors")]
    if not rel.lower().endswith(".png"):
        rel = rel + ".png"
    return png_prefix + rel


def row_for(zf, info, strip_prefix, png_prefix):
    t = load_safetensors(zf.read(info))
    data = t.get("data")
    if data is None or data.size == 0:
        x = y = np.zeros(0, np.float32)
    else:
        data = np.asarray(data, dtype=np.float32).reshape(-1, 2)
        x, y = data[:, 0], data[:, 1]
    sizes = t.get("sizes")
    rel = info.filename[len(strip_prefix):] if info.filename.startswith(strip_prefix) else info.filename
    return {"entry": info.filename,
            "key": entry_to_key(info.filename, strip_prefix, png_prefix),
            "study": rel.split("/")[0],
            "n": int(len(x)),
            "x": x.astype(np.float32).tolist(),
            "y": y.astype(np.float32).tolist(),
            "sizes": None if sizes is None else np.asarray(sizes, np.float32).ravel().tolist()}


def list_entries(zf):
    return [i for i in zf.infolist() if i.filename.endswith(".safetensors") and not i.is_dir()]


def cmd_convert(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(a.out, exist_ok=True)
    schema = pa.schema([("entry", pa.string()), ("key", pa.string()), ("study", pa.string()),
                        ("n", pa.int32()), ("x", pa.list_(pa.float32())), ("y", pa.list_(pa.float32())),
                        ("sizes", pa.list_(pa.float32()))])
    with zipfile.ZipFile(a.zip) as zf:
        entries = list_entries(zf)
        if a.limit:
            entries = entries[: a.limit]
        print(f"[guidance] {len(entries):,} entries")
        for part, start in enumerate(range(0, len(entries), a.rows_per_part)):
            path = os.path.join(a.out, f"part-{part:05d}.parquet")
            if os.path.exists(path):
                continue
            rows = [row_for(zf, e, a.strip_prefix, a.png_prefix)
                    for e in entries[start:start + a.rows_per_part]]
            table = pa.Table.from_pylist(rows, schema=schema)
            pq.write_table(table, path + ".partial", compression="zstd")
            os.replace(path + ".partial", path)
            print(f"[guidance] wrote {path} ({len(rows):,} rows)")
    return 0


def cmd_check(a):
    random.seed(a.seed)
    with zipfile.ZipFile(a.zip) as zf:
        entries = list_entries(zf)
        sample = random.sample(entries, min(a.sample, len(entries)))
        studies = {}
        flagged = 0
        for e in sample:
            r = row_for(zf, e, a.strip_prefix, a.png_prefix)
            s = studies.setdefault(r["study"], {"files": 0, "cells": 0, "with_sizes": 0, "bg_like": 0})
            s["files"] += 1
            s["cells"] += r["n"]
            if r["sizes"]:
                s["with_sizes"] += 1
                sz = np.array(r["sizes"])
                # a 'cell' far larger than the rest suggests the background label was included
                if len(sz) >= 3 and sz.max() > a.bg_ratio * np.median(sz):
                    s["bg_like"] += 1
                    flagged += 1
    print(f"sampled {len(sample)} of {len(entries):,} entries")
    print(f"{'study':<14}{'files':>7}{'cells/file':>12}{'with sizes':>12}{'bg-like':>9}")
    for k, s in sorted(studies.items()):
        print(f"{k:<14}{s['files']:>7}{s['cells'] / max(1, s['files']):>12.1f}{s['with_sizes']:>12}{s['bg_like']:>9}")
    print(f"\nfiles with a 'cell' > {a.bg_ratio:.0f}x the median size: {flagged}")
    print("If many files are flagged, the background-centroid bug likely affects the release: drop each\n"
          "file's largest 'cell' when its size is an outlier, and report it upstream.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", required=True)
    p.add_argument("--strip-prefix", default="CHAMMI-75_guidance/",
                   help="prefix of zip entries to remove before mapping to PNG keys (verify on Day 1)")
    p.add_argument("--png-prefix", default="CHAMMI-75/CHAMMI-75_train/",
                   help="prefix to add to form the PNG key in the bucket (verify on Day 1)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--out", required=True)
    c.add_argument("--rows-per-part", type=int, default=500_000)
    c.add_argument("--limit", type=int, default=0)
    k = sub.add_parser("check")
    k.add_argument("--sample", type=int, default=500)
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--bg-ratio", type=float, default=20.0)
    a = p.parse_args(argv)
    return cmd_convert(a) if a.cmd == "convert" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())

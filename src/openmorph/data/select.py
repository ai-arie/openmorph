"""Build pretraining key lists (D6) for tools/pack_shards.py.

Keys are S3 keys relative to s3://chammi-data/ (e.g. CHAMMI-75/CHAMMI-75_train/<study>/...),
written one per line as "key<TAB>size". Order: grouped by study (sorted), images shuffled
within a study with a fixed seed, the channels of one image kept adjacent. So shards are
study-coherent and every channel of an image sits in the same or the next shard.

Every key must exist in the S3 inventory (meta/s3_inventory.parquet); missing keys abort.
Keys in an exclusion Parquet (column `key`) are dropped, and so are keys already in other
key lists (--minus-keys, e.g. the small subset when building a full-set extension).

--order stratified (for extensions that may be downloaded only partly): images of every
study are shuffled, then interleaved across studies by fractional rank (j + 0.5) / n_study,
so every prefix of the list holds about the same fraction of each study. --max-tb cuts the
list (at an image boundary).

Usage
    python -m openmorph.data.select --metadata meta/CHAMMI-75_small_metadata.csv \
        --inventory meta/s3_inventory.parquet \
        --exclude-studies jump0001,hpa0018,hpa0023,idr0017,wtc0001 \
        --out manifests/pretrain_keys_small_part1.txt
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys

import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

TRAIN_PREFIX = "CHAMMI-75/CHAMMI-75_train/"


def metadata_path_to_key(path: str) -> str:
    """'CHAMMI-75_small/<study>/x.png' or 'CHAMMI-75_train/<study>/x.png' -> bucket key."""
    _, _, rest = path.partition("/")
    return TRAIN_PREFIX + rest


def build(metadata, inventory, include_studies=None, exclude_studies=(), exclude_keys=None, seed=0,
          minus_keys=(), order="study", max_bytes=None):
    t = pcsv.read_csv(metadata, convert_options=pcsv.ConvertOptions(
        include_columns=["experiment.study", "imaging.multi_channel_id", "storage.path"]))
    studies = t["experiment.study"].to_pylist()
    images = t["imaging.multi_channel_id"].to_pylist()
    paths = t["storage.path"].to_pylist()

    inv = pq.read_table(inventory, columns=["key", "size"])
    inv = inv.filter(pc.starts_with(inv["key"], TRAIN_PREFIX))
    size_of = dict(zip(inv["key"].to_pylist(), inv["size"].to_pylist()))
    excluded = set()
    if exclude_keys:
        excluded = set(pq.read_table(exclude_keys, columns=["key"])["key"].to_pylist())
    already = set()
    for f in minus_keys:
        with open(f) as fh:
            already.update(line.split("\t", 1)[0].strip() for line in fh if line.strip())

    by_study: dict[str, dict[str, list[str]]] = {}
    missing, dropped = [], 0
    for st, im, p in zip(studies, images, paths):
        if include_studies and st not in include_studies:
            continue
        if st in exclude_studies:
            continue
        k = metadata_path_to_key(p)
        if k in excluded:
            dropped += 1
            continue
        if k in already:
            continue
        if k not in size_of:
            missing.append(k)
            continue
        by_study.setdefault(st, {}).setdefault(im, []).append(k)
    if missing:
        raise SystemExit(f"{len(missing)} metadata keys are not in the S3 inventory, e.g. {missing[:3]}")

    ranked = []  # (rank, study, image)
    for st in sorted(by_study):
        ims = sorted(by_study[st])
        random.Random(f"{seed}-{st}").shuffle(ims)
        n = len(ims)
        for j, im in enumerate(ims):
            ranked.append(((j + 0.5) / n if order == "stratified" else 0.0, st, j, im))
    ranked.sort(key=lambda r: (r[0], r[1], r[2]) if order == "stratified" else (r[1], r[2]))
    out, total = [], 0
    for _, st, _, im in ranked:
        ks = sorted(by_study[st][im])
        b = sum(size_of[k] for k in ks)
        if max_bytes and total + b > max_bytes:
            break
        out += [(k, size_of[k]) for k in ks]
        total += b
    return out, dropped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", required=True)
    p.add_argument("--inventory", required=True)
    p.add_argument("--include-studies", default="")
    p.add_argument("--exclude-studies", default="")
    p.add_argument("--exclude-keys", default=None, help="Parquet with column 'key'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minus-keys", default="", help="comma-separated key lists whose keys are left out")
    p.add_argument("--order", choices=["study", "stratified"], default="study")
    p.add_argument("--max-tb", type=float, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    inc = set(filter(None, a.include_studies.split(",")))
    exc = set(filter(None, a.exclude_studies.split(",")))
    keys, dropped = build(a.metadata, a.inventory, inc, exc, a.exclude_keys, a.seed,
                          minus_keys=list(filter(None, a.minus_keys.split(","))), order=a.order,
                          max_bytes=a.max_tb * 1e12 if a.max_tb else None)
    with open(a.out, "w") as f:
        for k, s in keys:
            f.write(f"{k}\t{s}\n")
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:16]
    n_st = len({k.split("/")[2] for k, _ in keys})
    print(f"{a.out}: {len(keys):,} keys, {n_st} studies, {sum(s for _, s in keys) / 1e12:.3f} TB, "
          f"{dropped:,} dropped by exclusion list, sha256[:16]={h}")


if __name__ == "__main__":
    sys.exit(main())

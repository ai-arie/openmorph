"""Second stage of the content match: verify thumbnail candidates at full resolution.

Input: staging/content/match_*.parquet (best training match per benchmark channel, from
`content.py match`) and the thumbnail metas (pixel SHA-1). Output:
  meta/content_candidates.parquet   every pair with thumbnail NCC >= --review, with full-res NCC
  a summary on stdout (NCC distribution, confirmed copies per benchmark / study)
A pair is a confirmed copy if the pixel SHA-1 is identical, or if all of:
  * size ratio sqrt(train area / benchmark area) in [0.5, 2] (every benchmark item is a native-
    resolution crop or cell crop, so a whole-image copy has a similar size; without this rule a
    1,024 x 1,360 field shrunk to 48 x 48 "matches" a single red blood cell)
  * full-resolution NCC >= --confirm (benchmark channel in the matched flip/rotation vs. the
    training image area-resized to the same size)
  * high-pass NCC (image minus Gaussian blur, sigma 2) >= --confirm-hp; real copies score
    >= 0.95 in the positive control, smooth illumination gradients that look alike score ~0
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from openmorph.data.content import FLAT_STD, STAGE, split_channels

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OPS = [lambda x: x, lambda x: x[:, ::-1], lambda x: x[::-1], lambda x: x[::-1, ::-1],
       lambda x: x.T, lambda x: x[:, ::-1].T, lambda x: x[::-1].T, lambda x: x[::-1, ::-1].T]


def read(idx, key):
    import cv2
    r = idx.loc[key]
    with open(os.path.join(ROOT, str(r.shard)), "rb") as f:
        f.seek(int(r.offset))
        return cv2.imdecode(np.frombuffer(f.read(int(r["size"])), np.uint8), cv2.IMREAD_UNCHANGED)


def _ncc(b, t):
    b, t = b - b.mean(), t - t.mean()
    d = np.sqrt((b * b).sum() * (t * t).sum())
    return float((b * t).sum() / d) if d > 0 else 0.0


def full_ncc(idx, bkey, bch, tkey, var):
    import cv2
    b = split_channels(bkey, read(idx, bkey))[bch]
    b = np.ascontiguousarray(OPS[var](b)).astype(np.float32)
    t = read(idx, tkey)
    t = t if t.ndim == 2 else t[:, :, 0]
    t = cv2.resize(t.astype(np.float32), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
    hb, ht = b - cv2.GaussianBlur(b, (0, 0), 2), t - cv2.GaussianBlur(t, (0, 0), 2)
    return _ncc(b, t), _ncc(hb, ht)


_IDX = None


def _job(rows):
    import cv2
    cv2.setNumThreads(1)
    return [full_ncc(_IDX, *r) for r in rows]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--match", default="match_bench_*")
    p.add_argument("--train", nargs="+", required=True, help="thumbnail set names, e.g. t_a")
    p.add_argument("--index", nargs="+", required=True)
    p.add_argument("--review", type=float, default=0.90)
    p.add_argument("--confirm", type=float, default=0.95)
    p.add_argument("--confirm-hp", type=float, default=0.95)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", default="meta/content_candidates.parquet")
    a = p.parse_args(argv)
    m = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(os.path.join(STAGE, a.match + ".parquet")))], ignore_index=True)
    m["bench"] = m.bench_key.str.split("/").str[2]
    print(f"[verify] {len(m):,} benchmark channels matched; best-NCC quantiles:")
    print(m.groupby("bench").ncc.describe(percentiles=[0.5, 0.99, 0.999]).round(3).to_string())
    # exact pixel copies (any training channel, not only the best thumbnail match)
    bm = pq.read_table(os.path.join(STAGE, "bench_meta.parquet"), columns=["key", "channel", "sha1", "std"]).to_pandas()
    tm = pd.concat([pq.read_table(os.path.join(STAGE, f"{n}_meta.parquet"), columns=["key", "sha1", "std"]).to_pandas() for n in a.train])
    ex = bm[bm["std"] >= FLAT_STD].merge(tm[tm["std"] >= FLAT_STD][["key", "sha1"]].rename(columns={"key": "train_key"}), on="sha1")
    print(f"[verify] exact pixel copies (non-flat): {len(ex):,} benchmark channels")
    c = m[m.ncc >= a.review].copy()
    print(f"[verify] candidates with thumbnail NCC >= {a.review}: {len(c):,}")
    global _IDX
    _IDX = pd.concat([pq.read_table(os.path.join(ROOT, f)).to_pandas() for f in a.index]).set_index("key")
    bm2 = bm.rename(columns={"key": "bench_key", "channel": "bench_channel"})
    hw = pq.read_table(os.path.join(STAGE, "bench_meta.parquet"), columns=["key", "channel", "h", "w"]).to_pandas()
    c = c.merge(hw.rename(columns={"key": "bench_key", "channel": "bench_channel", "h": "bh", "w": "bw"}), on=["bench_key", "bench_channel"], how="left")
    th = pd.concat([pq.read_table(os.path.join(STAGE, f"{n}_meta.parquet"), columns=["key", "h", "w"]).to_pandas() for n in a.train])
    c = c.merge(th.rename(columns={"key": "train_key", "h": "th", "w": "tw"}), on="train_key", how="left")
    c["size_ratio"] = np.sqrt((c.th * c.tw) / (c.bh * c.bw))
    plaus = c.size_ratio.between(0.5, 2.0).to_numpy()
    print(f"[verify] size-plausible (ratio 0.5-2): {plaus.sum():,} of {len(c):,}")
    rows = list(zip(c.bench_key[plaus], c.bench_channel[plaus].astype(int), c.train_key[plaus], c.variant[plaus].astype(int)))
    from multiprocessing import Pool
    chunks = [rows[i:i + 200] for i in range(0, len(rows), 200)]
    with Pool(a.workers) as pool:
        res = [x for part in pool.map(_job, chunks) for x in part]
    c["full_ncc"] = np.nan
    c["hp_ncc"] = np.nan
    if res:
        c.loc[plaus, "full_ncc"] = [r[0] for r in res]
        c.loc[plaus, "hp_ncc"] = [r[1] for r in res]
    c["exact"] = c.set_index(["bench_key", "bench_channel"]).index.isin(ex.set_index(["key", "channel"]).index)
    c["confirmed"] = c.exact | (plaus & (c.full_ncc >= a.confirm) & (c.hp_ncc >= a.confirm_hp))
    c["train_study"] = c.train_key.str.split("/").str[2]
    print(f"[verify] confirmed copies: {int(c.confirmed.sum()):,} benchmark channels, {c[c.confirmed].train_key.nunique():,} training files")
    if len(c):
        print(c.groupby(["bench", "train_study"]).agg(cands=("ncc", "size"), confirmed=("confirmed", "sum"),
                                                     plausible=("size_ratio", lambda x: int(x.between(0.5, 2).sum())),
                                                     hp_max=("hp_ncc", "max")).to_string())
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=len(c) * 400 + 1e6, need_inodes=1, folder="meta")
    pq.write_table(pa.Table.from_pandas(c.drop(columns=["bench_row", "train_row"]), preserve_index=False), os.path.join(ROOT, a.out))
    print(f"[verify] wrote {a.out}")


if __name__ == "__main__":
    main()

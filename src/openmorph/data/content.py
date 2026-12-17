"""Content match between training images and benchmark images (03_DATA §4 step 3, D-024).

Catches copies that identifiers and file hashes miss: re-encoded files, flips/rotations,
rescaling and brightness/contrast changes of a whole image. Two signals per single-channel
image (benchmark images are split into their channels first):

  * pixel SHA-1 of the decoded 2-D uint8 array (+ shape): exact pixel copies in any file format
  * a 32x32 thumbnail (area-averaged), z-scored -> normalised cross-correlation (NCC) between
    every benchmark channel (in all 8 flips/rotations) and every training channel, on the GPUs

A crop that covers only a small part of a training image (e.g. idr0017's 512x512 crops of
2048x2048 fields) is NOT detectable this way; those are handled by the identifier rules.

Subcommands
  thumbs  --index meta/tar_index_a.parquet --set train --keys <run key list(s)> --name t_a
  thumbs  --index meta/tar_index_a.parquet --set bench --name bench
  match   --train t_a --bench bench --gpu-slice 0/8      (one process per GPU, via tools/gpu_run.sh)
  calib   --train t_a  (positive controls: synthetic flips/rescales/brightness/crops of training images)

Outputs go to staging/content/ (thumbnails, float16) and meta/content_*.parquet (small tables).
Files read are data only; nothing from the bucket is executed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
STAGE = os.path.join(ROOT, "staging", "content")
T = 32          # thumbnail side
FLAT_STD = 1.0  # thumbnails with a smaller std (on 0..255) carry no content: not matched, counted
TEST = "CHAMMI-75/CHAMMI-75_test/"


def guard(nbytes, inodes, folder):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=nbytes, need_inodes=inodes, folder=folder)


def n_channels(key: str, a: np.ndarray) -> int:
    """How many channels are stored side by side in one benchmark file."""
    if a.ndim == 3:
        return a.shape[2]
    if key.startswith(TEST + "CHAMMI/"):
        sub = key.split("/")[3]
        c = {"Allen": 3, "HPA": 4, "CP": 5}[sub]
    elif key.startswith(TEST + "Jump-CP/"):
        c = 5
    else:
        return 1
    assert a.shape[1] % c == 0, (key, a.shape)
    return c


def split_channels(key, a):
    c = n_channels(key, a)
    if a.ndim == 3:
        return [np.ascontiguousarray(a[:, :, i]) for i in range(c)]
    w = a.shape[1] // c
    return [np.ascontiguousarray(a[:, i * w:(i + 1) * w]) for i in range(c)]


def thumb(ch: np.ndarray):
    import cv2
    t = cv2.resize(ch.astype(np.float32), (T, T), interpolation=cv2.INTER_AREA)
    s = float(t.std())
    z = (t - t.mean()) / (s if s > 0 else 1.0)
    return z.astype(np.float16).ravel(), s


def _work(args):
    import cv2
    cv2.setNumThreads(1)
    shard, rows, is_bench = args
    out_meta, out_th = [], []
    fd = os.open(os.path.join(ROOT, shard), os.O_RDONLY)
    try:
        for key, off, size in rows:
            buf = os.pread(fd, size, off)
            a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
            if a is None:
                out_meta.append((key, -1, "", 0.0, 0, 0, "undecodable"))
                continue
            if a.dtype != np.uint8:
                a = (a.astype(np.float32) / max(1.0, float(a.max())) * 255).astype(np.uint8)
            chans = split_channels(key, a) if is_bench else [a if a.ndim == 2 else a[:, :, 0]]
            for i, ch in enumerate(chans):
                th, s = thumb(ch)
                sha = hashlib.sha1(np.int32(ch.shape).tobytes() + ch.tobytes()).hexdigest()
                out_meta.append((key, i, sha, s, ch.shape[0], ch.shape[1], ""))
                out_th.append(th)
    finally:
        os.close(fd)
    return out_meta, (np.stack(out_th) if out_th else np.zeros((0, T * T), np.float16))


def cmd_thumbs(a):
    idx = pq.read_table(os.path.join(ROOT, a.index)).to_pandas()
    is_bench = a.set == "bench"
    if is_bench:
        idx = idx[idx.key.str.startswith(TEST) & idx.key.str.contains(r"\.(?:png|tif|tiff)$", regex=True)]
    else:
        idx = idx[~idx.key.str.startswith(TEST)]
        if a.keys:
            keep = set()
            for p in a.keys:
                with open(os.path.join(ROOT, p)) as f:
                    keep.update(line.split("\t", 1)[0].strip() for line in f)
            idx = idx[idx.key.isin(keep)]
        for p in a.minus or []:
            drop = set(pq.read_table(os.path.join(ROOT, p), columns=["key"])["key"].to_pylist())
            idx = idx[~idx.key.isin(drop)]
    idx = idx.sort_values(["shard", "offset"])
    print(f"[thumbs] {a.name}: {len(idx):,} files in {idx.shard.nunique()} shards, {a.workers} workers", flush=True)
    tasks = []
    for shard, g in idx.groupby("shard", sort=False, observed=True):
        rows = list(zip(g.key, g.offset, g["size"]))
        for i in range(0, len(rows), 500):
            tasks.append((str(shard), rows[i:i + 500], is_bench))
    est = len(idx) * (5 if is_bench else 1) * T * T * 2
    guard(est, 4, "staging")
    os.makedirs(STAGE, exist_ok=True)
    metas, ths, t0, n = [], [], time.time(), 0
    with Pool(a.workers) as pool:
        for i, (m, th) in enumerate(pool.imap_unordered(_work, tasks, chunksize=1)):
            metas += m
            ths.append(th)
            n += len(m)
            if (i + 1) % 200 == 0:
                print(f"[thumbs] {i + 1}/{len(tasks)} tasks, {n:,} channels, {n / (time.time() - t0):.0f}/s", flush=True)
    meta = pd.DataFrame(metas, columns=["key", "channel", "sha1", "std", "h", "w", "error"])
    th = np.concatenate(ths)
    np.save(os.path.join(STAGE, f"{a.name}_thumbs.npy"), th)
    pq.write_table(pa.Table.from_pandas(meta, preserve_index=False), os.path.join(STAGE, f"{a.name}_meta.parquet"))
    print(f"[thumbs] wrote {a.name}: {len(meta):,} channels ({(meta.error != '').sum()} undecodable, "
          f"{(meta['std'] < FLAT_STD).sum():,} flat) in {time.time() - t0:.0f} s", flush=True)


def dihedral(x):
    """x: (n, T, T) -> (8n, T, T) in order variant-major."""
    import torch
    v = [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]
    v += [t.transpose(-1, -2) for t in v]
    return torch.cat(v)


def cmd_match(a):
    import torch
    i, k = map(int, a.gpu_slice.split("/"))
    dev = torch.device("cuda")
    tr_meta = pd.concat([pq.read_table(os.path.join(STAGE, f"{n}_meta.parquet")).to_pandas() for n in a.train], ignore_index=True)
    tr = np.concatenate([np.load(os.path.join(STAGE, f"{n}_thumbs.npy"), mmap_mode="r") for n in a.train])
    ok_tr = np.flatnonzero(tr_meta["std"].to_numpy() >= FLAT_STD)
    trg = torch.from_numpy(np.ascontiguousarray(tr[ok_tr])).to(dev)
    be_meta = pq.read_table(os.path.join(STAGE, f"{a.bench}_meta.parquet")).to_pandas()
    be = np.load(os.path.join(STAGE, f"{a.bench}_thumbs.npy"), mmap_mode="r")
    ok_be = np.flatnonzero(be_meta["std"].to_numpy() >= FLAT_STD)
    ok_be = ok_be[i::k]
    print(f"[match] slice {i}/{k}: {len(ok_be):,} benchmark channels x 8 variants vs {len(ok_tr):,} training channels", flush=True)
    rows, t0, B = [], time.time(), a.chunk
    for s in range(0, len(ok_be), B):
        ids = ok_be[s:s + B]
        x = torch.from_numpy(np.ascontiguousarray(be[ids])).to(dev).view(-1, T, T)
        q = dihedral(x).reshape(-1, T * T)                     # (8b, 1024)
        best = torch.full((len(ids),), -2.0, device=dev)
        arg = torch.zeros(len(ids), dtype=torch.long, device=dev)
        var = torch.zeros(len(ids), dtype=torch.long, device=dev)
        for c in range(0, trg.shape[0], a.train_chunk):
            sc = q @ trg[c:c + a.train_chunk].T                    # (8b, tc), fp16
            m, j = sc.max(1)
            m = m.float().view(8, -1) / (T * T)
            j = j.view(8, -1)
            mv, vv = m.max(0)
            jj = j.gather(0, vv[None])[0] + c
            upd = mv > best
            best = torch.where(upd, mv, best)
            arg = torch.where(upd, jj, arg)
            var = torch.where(upd, vv, var)
        b, g, v = best.cpu().numpy(), arg.cpu().numpy(), var.cpu().numpy()
        rows.append(pd.DataFrame({"bench_row": ids, "train_row": ok_tr[g], "variant": v, "ncc": b}))
        if (s // B) % 50 == 0:
            done = s + len(ids)
            print(f"[match] {done:,}/{len(ok_be):,} ({done / (time.time() - t0):.0f}/s)", flush=True)
    r = pd.concat(rows, ignore_index=True)
    r["bench_key"] = be_meta.key.to_numpy()[r.bench_row]
    r["bench_channel"] = be_meta.channel.to_numpy()[r.bench_row]
    r["train_key"] = tr_meta.key.to_numpy()[r.train_row]
    out = os.path.join(STAGE, f"match_{a.bench}_{'+'.join(a.train)}_{i}of{k}.parquet")
    pq.write_table(pa.Table.from_pandas(r, preserve_index=False), out)
    print(f"[match] wrote {out}: {len(r):,} rows; ncc>=0.9: {(r.ncc >= 0.9).sum():,}, >=0.95: {(r.ncc >= 0.95).sum():,} "
          f"in {time.time() - t0:.0f} s", flush=True)


def cmd_calib(a):
    """Positive controls: augment random training images, compare thumbnails with the original's."""
    import cv2
    idx = pq.read_table(os.path.join(ROOT, a.index)).to_pandas()
    idx = idx[~idx.key.str.startswith(TEST)].sample(a.n, random_state=1)
    rng = np.random.default_rng(1)
    res = []
    for r in idx.itertuples():
        with open(os.path.join(ROOT, r.shard), "rb") as f:
            f.seek(r.offset)
            im = cv2.imdecode(np.frombuffer(f.read(r.size), np.uint8), cv2.IMREAD_UNCHANGED)
        if im.ndim == 3:
            im = im[:, :, 0]
        t0, s0 = thumb(im)
        if s0 < FLAT_STD:
            continue
        h, w = im.shape
        for name in ["flip", "rot90", "bright", "gamma", "rescale50", "crop90", "crop75", "crop50", "jpeg", "combo"]:
            x = im.astype(np.float32)
            if name == "flip": x = x[:, ::-1]
            if name == "rot90": x = np.rot90(x)
            if name == "bright": x = np.clip(x * rng.uniform(0.5, 1.5) + rng.uniform(-20, 20), 0, 255)
            if name == "gamma": x = 255 * (x / 255) ** rng.uniform(0.6, 1.6)
            if name == "rescale50": x = cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            if name.startswith("crop"):
                f_ = int(name[4:]) / 100
                ch, cw = int(h * f_), int(w * f_)
                y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
                x = x[y0:y0 + ch, x0:x0 + cw]
            if name == "jpeg":
                x = cv2.imdecode(cv2.imencode(".jpg", x.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 0).astype(np.float32)
            if name == "combo":
                x = np.clip(np.rot90(x[::-1]) * 1.3, 0, 255)
                x = cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
            t1, _ = thumb(np.ascontiguousarray(x))
            # undo the geometric transform on the thumbnail side, as the 8-variant search does
            t1 = t1.astype(np.float32).reshape(T, T)
            if name == "flip": t1 = t1[:, ::-1]
            if name == "rot90": t1 = np.rot90(t1, -1)
            if name == "combo": t1 = np.rot90(t1, -1)[::-1]
            ncc = float((t0.astype(np.float32) * t1.ravel()).sum() / (T * T))
            res.append((name, ncc))
    d = pd.DataFrame(res, columns=["aug", "ncc"])
    print(d.groupby("aug").ncc.describe(percentiles=[0.01, 0.05, 0.5]).round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("thumbs")
    t.add_argument("--index", required=True)
    t.add_argument("--set", choices=["train", "bench"], required=True)
    t.add_argument("--keys", nargs="*")
    t.add_argument("--minus", nargs="*", default=["manifests/exclude_train_overlap.parquet", "manifests/exclude_train_duplicates.parquet"])
    t.add_argument("--name", required=True)
    t.add_argument("--workers", type=int, default=18)
    m = sp.add_parser("match")
    m.add_argument("--train", nargs="+", required=True)
    m.add_argument("--bench", required=True)
    m.add_argument("--gpu-slice", default="0/1")
    m.add_argument("--chunk", type=int, default=512)
    m.add_argument("--train-chunk", type=int, default=500_000)
    c = sp.add_parser("calib")
    c.add_argument("--index", required=True)
    c.add_argument("--n", type=int, default=300)
    a = p.parse_args(argv)
    {"thumbs": cmd_thumbs, "match": cmd_match, "calib": cmd_calib}[a.cmd](a)


if __name__ == "__main__":
    main()

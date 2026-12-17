"""DINO training data from tar shards, following MorphEm's sampling and augmentation.

MorphEm (CHAMMI-75 repo b84a4ec: `dataset/dataset.py` IterableImageArchive + GuidedCrop,
`models/dinov1/main_dino.py` TensorAugmentationDINO), per sample = one channel file:
  1. decode the PNG
  2. guided crop: study crop size (one of two options, height/width each x U[0.9, 1.1]) centred on a
     random cell centre, shifted to stay inside the image; studies with (-1, -1) use the whole image
  3. saturation noise: pixels == 255 -> U(200, 255); per-image instance norm (mean/std of the crop)
  4. 2 global crops RandomResizedCrop(224, scale 0.4-1, bicubic, antialias) + 8 local (96, scale
     0.05-0.4), each with independent horizontal and vertical flips (p = 0.5)
Epoch = one pass over all files of the plan in a fresh random order (MorphEm's
`samples_per_epoch` is never used by its loader; D-025).

Our differences (recorded in DECISIONS):
  * files of a study with a crop size but without centres: random crop of that size (MorphEm:
    silent whole image); counted per study
  * background centre dropped (G-bug); crops larger than the image are clamped to the image
  * the random resized crops are taken from the uint8 crop and normalised afterwards with the
    crop's own mean/std (resizing is linear, so this equals normalise-then-resize up to uint8
    rounding); keeps the worker->GPU transfer in uint8. Normalisation runs on the GPU.

Each item: (global uint8 [2,224,224], local uint8 [8,96,96], stats float32 [2] = mean, std,
study int64, mode int64 (0 = cell centre, 1 = random crop fallback, 2 = whole image)).
"""
from __future__ import annotations

import os
import random
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from openmorph.data.crop_sizes import CROP_SIZES

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
MODES = ("centroid", "random_fallback", "whole")


def crop_location(half_h, half_w, yc, xc, H, W):
    """MorphEm's get_crop_location (shift the window inside the image), plus clamping."""
    y1, y2, x1, x2 = yc - half_h, yc + half_h, xc - half_w, xc + half_w
    if y1 < 0:
        y2, y1 = y2 - y1, 0
    elif y2 > H:
        y1, y2 = y1 - (y2 - H), H
    if x1 < 0:
        x2, x1 = x2 - x1, 0
    elif x2 > W:
        x1, x2 = x1 - (x2 - W), W
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


def rrc_params(h, w, scale, ratio=(3 / 4, 4 / 3), rng=random):
    """torchvision RandomResizedCrop.get_params, without tensors."""
    area = h * w
    log_ratio = (np.log(ratio[0]), np.log(ratio[1]))
    for _ in range(10):
        target = area * rng.uniform(*scale)
        ar = np.exp(rng.uniform(*log_ratio))
        cw = int(round(np.sqrt(target * ar)))
        ch = int(round(np.sqrt(target / ar)))
        if 0 < cw <= w and 0 < ch <= h:
            return rng.randint(0, h - ch), rng.randint(0, w - cw), ch, cw
    in_ratio = w / h
    if in_ratio < ratio[0]:
        cw, ch = w, int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        ch, cw = h, int(round(h * ratio[1]))
    else:
        cw, ch = w, h
    return (h - ch) // 2, (w - cw) // 2, ch, cw


class DinoShards(IterableDataset):
    def __init__(self, run, rank=0, world=1, seed=0, n_local=8, global_scale=(0.4, 1.0), local_scale=(0.05, 0.4),
                 max_samples=None, samples_per_decode=1, shuffle_buffer=10000, crop_fallback="random", saturation_noise=True, guided_crops=True,
                 fixed_crops=False, prescale=None, u16_scale="max", float_views=False):
        d = os.path.join(ROOT, "staging", "runs", run)
        self.index = np.load(os.path.join(d, "index.npy"), mmap_mode="r")
        self.xy_path = os.path.join(d, "xy.npy")
        self.shards = [os.path.join(ROOT, s) for s in open(os.path.join(d, "shards.txt")).read().split()]
        self.studies = open(os.path.join(d, "studies.txt")).read().split()
        self.sizes = [CROP_SIZES.get(s, [(-1, -1)]) for s in self.studies]
        self.rank, self.world, self.seed = rank, world, seed
        self.n_local, self.gs, self.ls = n_local, global_scale, local_scale
        self.epoch = 0
        self.max_samples = max_samples
        self.k = samples_per_decode
        self.buffer = shuffle_buffer
        # D-036 MorphEm-exact options: crop_fallback "whole" = files without centres use the whole image (MorphEm's
        # silent fallback); saturation_noise False = what D-036 believed MorphEm did. D-052 correction: MorphEm's
        # noise DOES fire (v2.ToTensor passes its float16 tensor through), so the default True matches MorphEm.
        assert crop_fallback in ("random", "whole"), crop_fallback
        self.crop_fallback, self.saturation_noise = crop_fallback, bool(saturation_noise)
        # D-042 diagnostic: guided_crops False = every file uses the whole image (what MorphEm's loader does when its
        # guidance lookup misses: `else: pass`); default True = every run so far
        self.guided = bool(guided_crops)
        # D-053 diagnostic: fixed_crops True = MorphEm's effective behaviour (D-052 point 6): its loader reseeds Python's
        # random with 42 in every worker at every epoch, so each file gets the SAME guided crop (size option, size
        # jitter, centre or fallback location) in every epoch, and the file order never changes. Here: the guided-crop
        # choices of a file come from a Random seeded by (seed, file row), identical in every epoch and for all k
        # samples of a decode; the permutation ignores the epoch. Random resized crops, flips, saturation noise and
        # the shuffle buffer stay random (MorphEm: torch RNG, fresh each epoch). Default False = every run so far,
        # with the RNG calls in exactly the old order.
        self.fixed = bool(fixed_crops)
        # D-065 loss-probe diagnostics (defaults = every run so far): prescale f resizes each decoded image by f
        # (INTER_AREA down / INTER_CUBIC up) before the guided crop, cell centres scaled with it, crop sizes NOT scaled
        # (= training files stored at another resolution); u16_scale "p999" maps 16-bit images to 8 bit by their
        # 99.9th percentile (clipped) instead of their maximum.
        self.prescale = float(prescale) if prescale else None
        assert u16_scale in ("max", "p999"), u16_scale
        self.u16 = u16_scale
        # D-078 B: float_views True = the random resized crops are resized in float32 and handed over as float16
        # (MorphEm resizes its float16 tensor, D-052 point 4), instead of being rounded to uint8 after the resize.
        # Default False = every run so far (uint8 views, bit-identical code path).
        self.float_views = bool(float_views)

    def __len__(self):
        return len(self.index) // self.world * self.k

    def set_epoch(self, e):
        self.epoch = e

    def _fd(self, i):
        fd = self._fds.get(i)
        if fd is None:
            if len(self._fds) >= 128:
                os.close(self._fds.popitem(last=False)[1])
            fd = self._fds[i] = os.open(self.shards[i], os.O_RDONLY)
        else:
            self._fds.move_to_end(i)
        return fd

    def __iter__(self):
        import cv2
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        self._fds = OrderedDict()
        xy = np.load(self.xy_path, mmap_mode="r")
        n = len(self.index)
        perm = np.random.default_rng((self.seed, 0 if self.fixed else self.epoch)).permutation(n)
        perm = perm[: (n // self.world) * self.world][self.rank::self.world][wid::nw]
        if self.max_samples:
            perm = perm[: self.max_samples // nw]
        rng = random.Random(hash((self.seed, self.epoch, self.rank, wid)))
        nprng = np.random.default_rng((self.seed, self.epoch, self.rank, wid, 1))
        buf_ = []
        for j in perm:
            r = self.index[j]
            buf = os.pread(self._fd(int(r["shard"])), int(r["size"]), int(r["offset"]))
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3:
                img = img[:, :, 0]
            if img.dtype != np.uint8:
                top = int(img.max()) if self.u16 == "max" else float(np.percentile(img, 99.9))
                img = np.clip(img.astype(np.float32) * (255.0 / max(1, top)), 0, 255).astype(np.uint8)
            if self.prescale:
                f = self.prescale
                img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            st = int(r["study"])
            for _ in range(self.k):
                crng = random.Random(self.seed * 1_000_003 + int(j)) if self.fixed else rng
                item = self._sample(img, r, st, xy, rng, nprng, cv2, crng)
                if len(buf_) < self.buffer:
                    buf_.append(item)
                else:
                    i = rng.randrange(self.buffer)
                    yield buf_[i]
                    buf_[i] = item
        rng.shuffle(buf_)
        yield from buf_

    def _sample(self, img, r, st, xy, rng, nprng, cv2, crng=None):
        crng = rng if crng is None else crng          # guided-crop choices (fixed per file when self.fixed)
        H, W = img.shape
        base = crng.choice(self.sizes[st]) if self.guided else (-1, -1)
        mode = 2
        if base != (-1, -1):
            ch = crng.randint(int(base[0] * 0.9), int(base[0] * 1.1))
            cw = crng.randint(int(base[1] * 0.9), int(base[1] * 1.1))
            if r["ccount"] > 0:
                c = xy[int(r["cstart"]) + crng.randrange(int(r["ccount"]))]
                xc, yc, mode = int(c[0]), int(c[1]), 0
                if self.prescale:
                    xc, yc = int(xc * self.prescale), int(yc * self.prescale)
            elif self.crop_fallback == "random":
                xc, yc, mode = crng.randint(0, W), crng.randint(0, H), 1
            if mode != 2:
                x1, y1, x2, y2 = crop_location(ch // 2, cw // 2, yc, xc, H, W)
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    img = img[y1:y2, x1:x2]
                else:
                    mode = 2
        img = np.ascontiguousarray(img)
        n_sat = int(np.count_nonzero(img == 255)) if self.saturation_noise and cv2.minMaxLoc(img)[1] >= 255 else 0
        if n_sat:
            img = img.copy()
            img[img == 255] = nprng.integers(200, 256, n_sat, dtype=np.uint8)
        m, sd = cv2.meanStdDev(img)
        stats = np.array([m[0, 0], sd[0, 0]], np.float32)
        h, w = img.shape
        if self.float_views:
            img = img.astype(np.float32)
        out = []
        for k, (size, scale) in enumerate([(224, self.gs)] * 2 + [(96, self.ls)] * self.n_local):
            i0, j0, hh, ww = rrc_params(h, w, scale, rng=rng)
            c = img[i0:i0 + hh, j0:j0 + ww]
            c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if hh > size and ww > size else cv2.INTER_CUBIC)
            if rng.random() < 0.5:
                c = c[:, ::-1]
            if rng.random() < 0.5:
                c = c[::-1]
            out.append(np.ascontiguousarray(c, dtype=np.float16) if self.float_views else np.ascontiguousarray(c))
        return (torch.from_numpy(np.stack(out[:2])), torch.from_numpy(np.stack(out[2:])),
               torch.from_numpy(stats), st, mode)

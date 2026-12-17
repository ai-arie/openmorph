"""The shard file system (openmorph.eval.shardfs) returns exactly what the original readers return
on the same file extracted to disk. Run with --basetemp in node-local scratch (files are tiny)."""
from __future__ import annotations

import os
import random

import numpy as np
import pytest

from openmorph.eval import shardfs

CASES = [  # (bench, suffix, reader)
    ("CHAMMI", ".ome.tiff", "skimage"), ("CHAMMI", ".png", "skimage"),
    ("HPAv23", ".png", "cv2"), ("Jump-CP", ".png", "skimage"),
    ("idr0017", ".png", "read_image"), ("idr0017", ".safetensors", "load_file"),
    ("rbc-mc", ".ome.tif", "skimage"),
]


def _orig_read(reader, path):
    if reader == "skimage":
        import skimage.io
        return skimage.io.imread(path)
    if reader == "cv2":
        import cv2
        return cv2.imread(path, -1)
    if reader == "read_image":
        import torchvision.io
        return torchvision.io.read_image(path).numpy()
    import safetensors.torch
    return {k: v.numpy() for k, v in safetensors.torch.load_file(path).items()}


@pytest.mark.parametrize("bench,suffix,reader", CASES)
def test_same_as_file_on_disk(bench, suffix, reader, tmp_path):
    fs = shardfs.ShardFS(bench)
    keys = [k for k in fs.rel if k.endswith(suffix)]
    assert keys
    sample = random.Random(0).sample(keys, min(5, len(keys)))
    # originals first (before patching), on extracted copies
    want = []
    for k in sample:
        p = tmp_path / k.replace("/", "_")
        p.write_bytes(fs.read(shardfs.BENCH + k))
        want.append(_orig_read(reader, str(p)))
    shardfs.install(bench)
    for k, w in zip(sample, want):
        got = _orig_read(reader, shardfs.BENCH + k)
        if isinstance(w, dict):
            assert w.keys() == got.keys() and all(np.array_equal(w[x], got[x]) for x in w)
        else:
            assert w.dtype == got.dtype and w.shape == got.shape and np.array_equal(w, got), k
    assert os.path.exists(shardfs.BENCH + sample[0])
    d = os.path.dirname(shardfs.BENCH + sample[0])
    assert os.path.basename(sample[0]) in os.listdir(d)

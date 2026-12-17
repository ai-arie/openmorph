"""Read-only virtual file system over the benchmark tar shards (D-030).

The CHAMMI-75 benchmark scripts read image files from a folder. Here those files live inside
tar shards (project rule 2: never extracted). `install(bench)` patches the file readers the
scripts use so that a path under <ROOT>/benchmarks/<bench>/ that does not exist on disk is served
straight from its shard (os.pread at the byte offset in meta/tar_index_a.parquet):

    cv2.imread, skimage.io.imread, torchvision.io.read_image, safetensors.torch.load_file,
    os.path.exists / isfile / isdir, os.listdir, glob.glob (also recursive "**").

Files that exist on disk (the CSV metadata next to the shards) are read as usual. Every patched
reader decodes the same bytes with the same library call the original makes on a file, so the
result is identical; tests/test_eval_shardfs.py checks that against files extracted to scratch.

Key mapping: <ROOT>/benchmarks/<rest>  <->  CHAMMI-75/CHAMMI-75_test/<rest>.
"""
from __future__ import annotations

import fnmatch
import io
import os
import re

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
BENCH = os.path.join(ROOT, "benchmarks") + os.sep
PREFIX = "CHAMMI-75/CHAMMI-75_test/"
INDEX = os.path.join(ROOT, "meta", "tar_index_a.parquet")
_REAL_EXISTS = os.path.exists      # originals, kept before install() patches os.path
_REAL_ABSPATH = os.path.abspath


class ShardFS:
    def __init__(self, bench: str):
        t = pq.read_table(INDEX, columns=["key", "shard", "offset", "size"])
        t = t.filter(pc.starts_with(t["key"], PREFIX + bench + "/"))
        rel = pc.utf8_slice_codeunits(t["key"], len(PREFIX)).to_pylist()
        shards = t["shard"].to_pylist()
        self.shard_names = sorted(set(shards))
        sid = {s: i for i, s in enumerate(self.shard_names)}
        self.pos = {r: i for i, r in enumerate(rel)}
        self.sid = np.array([sid[s] for s in shards], np.int32)
        self.off = t["offset"].to_numpy()
        self.size = t["size"].to_numpy()
        self.rel = rel
        dirs: dict[str, set] = {}
        for r in rel:
            parts = r.split("/")
            for d in range(len(parts)):
                dirs.setdefault("/".join(parts[:d]), set()).add(parts[d])
        self.dirs = dirs
        self._fds: dict = {}
        self._pid = os.getpid()

    # path helpers
    @staticmethod
    def rel_of(path):
        if not isinstance(path, (str, os.PathLike)):
            return None
        p = _REAL_ABSPATH(os.fspath(path))
        return p[len(BENCH):] if p.startswith(BENCH) else None

    def has_file(self, path):
        r = self.rel_of(path)
        return r is not None and r in self.pos and not _REAL_EXISTS(path)

    def has_dir(self, path):
        r = self.rel_of(path)
        return r is not None and r.rstrip("/") in self.dirs

    def read(self, path) -> bytes:
        i = self.pos[self.rel_of(path)]
        if os.getpid() != self._pid:          # DataLoader worker after fork: own descriptors
            self._fds, self._pid = {}, os.getpid()
        s = int(self.sid[i])
        fd = self._fds.get(s)
        if fd is None:
            fd = self._fds[s] = os.open(os.path.join(ROOT, self.shard_names[s]), os.O_RDONLY)
        b = os.pread(fd, int(self.size[i]), int(self.off[i]))
        assert len(b) == int(self.size[i]), f"short read for {path}"
        return b

    def listdir(self, path):
        return sorted(self.dirs[self.rel_of(path).rstrip("/")])

    def glob(self, pattern, recursive=False):
        r = self.rel_of(pattern)
        if r is None:
            return None
        if recursive and "**" in r:
            rx = re.compile(_glob_to_regex(r))
            return [BENCH + k for k in self.rel if rx.fullmatch(k)]
        return [BENCH + k for k in self.rel if fnmatch.fnmatchcase(k, r) and k.count("/") == r.count("/")]


def _glob_to_regex(pat):
    """Glob with recursive '**' -> regex over '/'-separated keys (as glob.glob(recursive=True))."""
    out, i = "", 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out += "(?:[^/]+/)*"
            i += 3
        elif pat[i] == "*":
            out += "[^/]*"
            i += 1
        elif pat[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pat[i])
            i += 1
    return out


FS: ShardFS | None = None


def install(bench: str) -> ShardFS:
    """Patch the readers for <ROOT>/benchmarks/<bench>/. Call before the benchmark script imports run."""
    global FS
    FS = fs = ShardFS(bench)

    import glob as _glob
    import cv2
    import os.path as _osp

    _exists, _isfile, _isdir, _listdir, _glob0 = _REAL_EXISTS, _osp.isfile, _osp.isdir, os.listdir, _glob.glob
    _osp.exists = lambda p: _exists(p) or fs.has_file(p) or fs.has_dir(p)
    _osp.isfile = lambda p: _isfile(p) or fs.has_file(p)
    _osp.isdir = lambda p: _isdir(p) or fs.has_dir(p)

    def listdir(p="."):
        real = _listdir(p) if _isdir(p) else []
        return sorted(set(real) | set(fs.listdir(p))) if fs.has_dir(p) else real
    os.listdir = listdir

    def glob(pattern, *a, recursive=False, **kw):
        real = _glob0(pattern, *a, recursive=recursive, **kw)
        virt = fs.glob(pattern, recursive=recursive)
        return real + [v for v in (virt or []) if v not in set(real)]
    _glob.glob = glob

    _imread = cv2.imread
    def imread(path, flags=cv2.IMREAD_COLOR):
        if fs.has_file(path):
            return cv2.imdecode(np.frombuffer(fs.read(path), np.uint8), flags)
        return _imread(path, flags)
    cv2.imread = imread

    import skimage.io
    _sk = skimage.io.imread
    def sk_imread(fname, *a, **kw):
        if fs.has_file(fname):
            return _sk_decode(fs.read(fname), os.fspath(fname), _sk, *a, **kw)
        return _sk(fname, *a, **kw)
    skimage.io.imread = sk_imread

    import torchvision.io
    import torch
    _ri = torchvision.io.read_image
    def read_image(path, mode=torchvision.io.ImageReadMode.UNCHANGED, apply_exif_orientation=False):
        if fs.has_file(path):
            data = torch.frombuffer(bytearray(fs.read(path)), dtype=torch.uint8)
            return torchvision.io.decode_image(data, mode=mode, apply_exif_orientation=apply_exif_orientation)
        return _ri(path, mode, apply_exif_orientation)
    torchvision.io.read_image = read_image

    import safetensors.torch as st
    _lf = st.load_file
    def load_file(filename, device="cpu"):
        if fs.has_file(filename):
            out = st.load(fs.read(filename))
            return {k: v.to(device) for k, v in out.items()} if device != "cpu" else out
        return _lf(filename, device=device)
    st.load_file = load_file
    return fs


def _sk_decode(b: bytes, name: str, orig, *a, **kw):
    """skimage.io.imread on bytes. skimage dispatches on the file name: .tif/.tiff -> tifffile,
    everything else -> imageio v3. Same calls here, on a BytesIO."""
    if a or kw:
        raise NotImplementedError(f"skimage.io.imread with extra arguments on a shard file: {a} {kw}")
    low = name.lower()
    if low.endswith((".tif", ".tiff")):
        import tifffile
        return tifffile.imread(io.BytesIO(b))
    import imageio.v3 as iio
    return iio.imread(b, extension=os.path.splitext(low)[1])

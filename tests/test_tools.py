"""Tests for the storage guard, shard packer and centroid converter.

Run: python -m pytest -q tests/test_tools.py
"""
import io
import json
import os
import sys
import tarfile
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import guidance_to_parquet as gtp  # noqa: E402
import pack_shards  # noqa: E402
from storage_guard import Guard, StorageBudgetExceeded, parse_size  # noqa: E402


def cfg(root, bytes_="1MB", inodes=100, caps=None):
    return {"project": {"root": str(root)},
            "budget": {"bytes": bytes_, "inodes": inodes, "warn": 0.75, "stop": 0.85,
                       "min_free_fs_bytes": 0},
            "usage": {"method": "walk", "cache_seconds": 0},
            "caps": caps if caps is not None else {"shards": "800KB", "staging": "10KB"}}


def write_toml(path, root, bytes_, inodes, caps):
    lines = ["[project]", f'root = "{root}"', "[budget]", f"bytes = {bytes_}", f"inodes = {inodes}",
             "warn = 0.75", "stop = 0.85", "min_free_fs_bytes = 0", "[usage]", 'method = "walk"',
             "cache_seconds = 0", "[caps]"] + [f'"{k}" = {v}' for k, v in caps.items()]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- storage guard
def test_parse_size():
    assert parse_size("7TB") == 7e12
    assert parse_size("1.5 GiB") == 1.5 * 2**30
    assert parse_size(5) == 5.0


def test_guard_bytes_inodes_and_caps(tmp_path):
    (tmp_path / "shards").mkdir()
    (tmp_path / "shards" / "a.bin").write_bytes(b"x" * 500_000)
    g = Guard(cfg(tmp_path))
    g.ensure(need_bytes=100_000, need_inodes=1, folder="shards")           # fits
    with pytest.raises(StorageBudgetExceeded, match="bytes"):
        g.ensure(need_bytes=400_000, folder="shards")                      # > 85% of 1 MB
    with pytest.raises(StorageBudgetExceeded, match="cap"):
        g.ensure(need_bytes=20_000, folder="staging")                      # over 10 KB cap
    with pytest.raises(StorageBudgetExceeded, match="no cap"):
        g.ensure(need_bytes=1, folder="elsewhere")                         # unknown folder refused
    for i in range(90):                                                    # inode budget 100, stop 85
        (tmp_path / f"f{i}").write_bytes(b"")
    with pytest.raises(StorageBudgetExceeded, match="inodes"):
        g.ensure(need_inodes=1)


def test_guard_level_and_cli(tmp_path, capsys):
    import storage_guard
    conf = tmp_path / "s.toml"
    root = tmp_path / "proj"
    root.mkdir()
    write_toml(conf, root, 1000, 100, {"shards": 1000})
    assert storage_guard.main(["--config", str(conf), "status"]) == 0
    (root / "big").write_bytes(b"x" * 900)
    assert storage_guard.main(["--config", str(conf), "status"]) == 1       # STOP level
    assert storage_guard.main(["--config", str(conf), "check", "--need", "10"]) == 1
    assert "REFUSED" in capsys.readouterr().out


# ---------------------------------------------------------------- shard packer
def make_files(base, n, size=1000):
    keys = []
    for i in range(n):
        k = f"study{i % 3}/plate1/img{i:04d}_ch{i % 5}.png"
        p = base / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i % 256]) * size)
        keys.append(k)
    return keys


def test_pack_shards_roundtrip_resume_and_no_temp_files(tmp_path):
    src = tmp_path / "src"
    root = tmp_path / "proj"
    root.mkdir()
    keys = make_files(src, 25)
    (tmp_path / "keys.txt").write_text("\n".join(f"{k}\t1000" for k in keys) + "\n")
    conf = tmp_path / "s.toml"
    write_toml(conf, root, 10_000_000, 1000, {"shards/originals": 10_000_000})
    args = ["--keys", str(tmp_path / "keys.txt"), "--source", f"file://{src}",
            "--out", "shards/originals/test", "--files-per-shard", "10", "--workers", "4",
            "--config", str(conf)]
    assert pack_shards.main(args) == 0
    out = root / "shards/originals/test"
    files = sorted(os.listdir(out))
    assert files == ["manifest.jsonl", "shard-000000.tar", "shard-000001.tar", "shard-000002.tar"]
    got = {}
    for f in files[1:]:
        with tarfile.open(out / f) as t:
            idx = json.loads(t.extractfile("__index__.json").read())
            for m in idx["members"]:
                got[m["key"]] = t.extractfile(m["key"]).read()
    assert set(got) == set(keys)
    assert all(got[k] == (src / k).read_bytes() for k in keys)
    assert sum(1 for _ in open(out / "manifest.jsonl")) == 25
    # resume: nothing new is written, manifest unchanged
    assert pack_shards.main(args) == 0
    assert sum(1 for _ in open(out / "manifest.jsonl")) == 25


def test_pack_shards_stops_on_budget(tmp_path):
    src = tmp_path / "src"
    root = tmp_path / "proj"
    root.mkdir()
    keys = make_files(src, 30, size=1000)
    (tmp_path / "keys.txt").write_text("\n".join(f"{k}\t1000" for k in keys) + "\n")
    conf = tmp_path / "s.toml"
    write_toml(conf, root, 10_000_000, 1000, {"shards/originals": 25_000})   # cap fits ~2 shards
    rc = pack_shards.main(["--keys", str(tmp_path / "keys.txt"), "--source", str(src),
                           "--out", "shards/originals/t", "--files-per-shard", "10",
                           "--workers", "2", "--config", str(conf)])
    assert rc == 3
    out = root / "shards/originals/t"
    assert not any(f.endswith(".partial") for f in os.listdir(out))
    assert len([f for f in os.listdir(out) if f.endswith(".tar")]) < 3


# ---------------------------------------------------------------- centroid converter
def safetensors_bytes(tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": {"float32": "F32", "int64": "I64", "float64": "F64"}[str(arr.dtype)],
                        "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    return len(h).to_bytes(8, "little") + h + b"".join(blobs)


def make_zip(path, n_files=20):
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for i in range(n_files):
            n = 5 + i
            data = rng.uniform(0, 1000, size=(n, 2)).astype(np.float32)
            t = {"data": data}
            if i % 2 == 0:
                sizes = rng.uniform(200, 400, size=n).astype(np.float32)
                if i % 4 == 0:
                    sizes[0] = 500_000.0                     # background-like outlier
                t["sizes"] = sizes
            z.writestr(f"CHAMMI-75_guidance/study{i % 2}/img{i:03d}_ch0.safetensors", safetensors_bytes(t))
    return path


def test_safetensors_reader():
    arr = np.arange(6, dtype=np.float32).reshape(3, 2)
    out = gtp.load_safetensors(safetensors_bytes({"data": arr}))
    assert np.array_equal(out["data"], arr)


def test_guidance_convert_and_check(tmp_path, capsys):
    import pyarrow.parquet as pq
    z = make_zip(tmp_path / "g.zip")
    out = tmp_path / "parquet"
    assert gtp.main(["--zip", str(z), "convert", "--out", str(out), "--rows-per-part", "8"]) == 0
    parts = sorted(os.listdir(out))
    assert parts == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
    t = [r for p in parts for r in pq.read_table(out / p).to_pylist()]
    assert len(t) == 20
    r0 = next(r for r in t if r["entry"].endswith("img000_ch0.safetensors"))
    assert r0["key"] == "CHAMMI-75/CHAMMI-75_train/study0/img000_ch0.png"
    assert r0["study"] == "study0" and r0["n"] == 5 and len(r0["x"]) == 5 and r0["sizes"] is not None
    r1 = next(r for r in t if r["entry"].endswith("img001_ch0.safetensors"))
    assert r1["sizes"] is None
    assert gtp.main(["--zip", str(z), "check", "--sample", "20"]) == 0
    assert "'cell' > 20x the median size: 5" in capsys.readouterr().out

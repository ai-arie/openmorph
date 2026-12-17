"""No train/benchmark overlap (project rule 4). Must pass before every pretraining job.

Fails if the exclusion list is missing, or if any key in any pretraining key list
(manifests/pretrain_keys_*.txt) or in any packed shard manifest under shards/originals/
is in manifests/exclude_train_overlap.parquet. The optional Stage 2 control `s_leak` is
the only run allowed to use excluded keys; its key lists must be named *_leak.txt and are
skipped here, and its extra shards live under shards/originals/leak/ (also skipped; D-030).

Stale packed keys (D-030): manifests/packed_excluded_v2b.txt lists the files that were packed under
exclusion list v1 and are excluded by v2b (1,040 hpa0018 files in full_ext3). They may stay in shard
manifests and download lists, but never in a run's key list (pretrain_keys_<run>.txt of a plan).
"""
from __future__ import annotations

import glob
import json
import os

import pyarrow.parquet as pq
import pytest

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXCL = os.path.join(ROOT, "manifests", "exclude_train_overlap.parquet")
STALE = os.path.join(ROOT, "manifests", "packed_excluded_v2b.txt")


def stale_keys():
    if not os.path.exists(STALE):
        return set()
    with open(STALE) as f:
        return {line.strip() for line in f if line.strip()}


def run_key_list_paths():
    out = set()
    for pj in glob.glob(os.path.join(ROOT, "staging", "runs", "*", "plan.json")):
        out.add(os.path.join(ROOT, json.load(open(pj))["key_list"]))
    return out


@pytest.fixture(scope="module")
def excluded():
    assert os.path.exists(EXCL), "manifests/exclude_train_overlap.parquet is missing (gate G-overlap)"
    keys = set(pq.read_table(EXCL, columns=["key"])["key"].to_pylist())
    assert keys, "exclusion list is empty"
    return keys


def key_lists():
    return sorted(p for p in glob.glob(os.path.join(ROOT, "manifests", "pretrain_keys_*.txt"))
                  if not p.endswith("_leak.txt"))


def shard_manifests():
    leak = os.path.join(ROOT, "shards", "originals", "leak") + os.sep
    return sorted(p for p in glob.glob(os.path.join(ROOT, "shards", "originals", "**", "manifest.jsonl"), recursive=True)
                  if not p.startswith(leak))


def test_there_are_key_lists():
    assert key_lists(), "no manifests/pretrain_keys_*.txt found"


@pytest.mark.parametrize("path", key_lists(), ids=os.path.basename)
def test_key_list_has_no_excluded_key(path, excluded):
    ok = set() if path in run_key_list_paths() else stale_keys()
    with open(path) as f:
        bad = [k for k in (line.split("\t", 1)[0].strip() for line in f) if k in excluded and k not in ok]
    assert not bad, f"{len(bad)} excluded keys in {path}, e.g. {bad[:3]}"


@pytest.mark.parametrize("path", shard_manifests(), ids=lambda p: os.path.relpath(p, ROOT))
def test_packed_shards_have_no_excluded_key(path, excluded):
    ok = stale_keys()
    bad = []
    with open(path) as f:
        for line in f:
            if line.strip():
                k = json.loads(line)["key"]
                if k in excluded and k not in ok:
                    bad.append(k)
    assert not bad, f"{len(bad)} excluded keys packed in {path}, e.g. {bad[:3]}"


def run_key_lists():
    """Final key lists of runs that have a plan (staging/runs/<run>/plan.json)."""
    out = []
    for pj in sorted(glob.glob(os.path.join(ROOT, "staging", "runs", "*", "plan.json"))):
        kl = json.load(open(pj))["key_list"]
        if not kl.endswith("_leak.txt"):
            out.append(os.path.join(ROOT, kl))
    return out


def keeps_duplicates(path):
    """True if the run's plan was built with --keep-duplicates (D-031: matched small-subset arms only)."""
    for pj in glob.glob(os.path.join(ROOT, "staging", "runs", "*", "plan.json")):
        m = json.load(open(pj))
        if os.path.join(ROOT, m["key_list"]) == path:
            return bool(m.get("keep_duplicates")) and m["run"].startswith("s_small_")
    return False


@pytest.fixture(scope="module")
def etags():
    t = pq.read_table(os.path.join(ROOT, "meta", "s3_inventory_etag.parquet"), columns=["key", "etag"])
    return dict(zip(t["key"].to_pylist(), t["etag"].to_pylist()))


@pytest.mark.parametrize("path", run_key_lists(), ids=os.path.basename)
def test_run_key_list_has_no_duplicate_content(path, etags):
    """No two files of a run have the same content (MD5 = S3 ETag), D-024."""
    with open(path) as f:
        keys = [line.split("\t", 1)[0].strip() for line in f if line.strip()]
    assert len(keys) == len(set(keys)), "a key appears twice"
    missing = [k for k in keys if k not in etags]
    assert not missing, f"{len(missing)} keys not in the S3 inventory, e.g. {missing[:2]}"
    if keeps_duplicates(path):
        pytest.skip("duplicates kept by design (D-031); see test_run_key_list_has_no_copy_of_an_excluded_file")
    seen, dup = {}, []
    for k in keys:
        e = etags[k]
        if e in seen:
            dup.append((seen[e], k))
        seen[e] = k
    assert not dup, f"{len(dup)} duplicate-content pairs, e.g. {dup[:2]}"


@pytest.mark.parametrize("path", run_key_lists(), ids=os.path.basename)
def test_run_key_list_has_no_copy_of_an_excluded_file(path, etags, excluded):
    """No file of a run has the content (MD5 = single-part S3 ETag, and size) of an overlap-excluded file (D-031)."""
    t = pq.read_table(os.path.join(ROOT, "meta", "s3_inventory_etag.parquet"), columns=["key", "size", "etag"]).to_pandas()
    t = t[~t.etag.str.contains("-")]                       # multipart ETags are not MD5s
    bad_content = set(zip(t.etag[t.key.isin(excluded)], t["size"][t.key.isin(excluded)]))
    sig = dict(zip(t.key, zip(t.etag, t["size"])))
    with open(path) as f:
        keys = [line.split("\t", 1)[0].strip() for line in f if line.strip()]
    hit = [k for k in keys if sig.get(k) in bad_content]
    assert not hit, f"{len(hit)} files with the content of an excluded file in {path}, e.g. {hit[:2]}"


def test_stale_keys_are_excluded_and_few(excluded):
    st = stale_keys()
    assert st <= excluded, "a key in packed_excluded_v2b.txt is not excluded"
    assert len(st) <= 1040, f"{len(st)} stale packed keys, D-030 allows 1,040"

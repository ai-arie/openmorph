"""Run one CHAMMI-75 benchmark script (repo b84a4ec, read-only clone in venvs/refs/CHAMMI-75) unchanged,
with (1) benchmark files served from the tar shards (openmorph.eval.shardfs), (2) our `models` module
(openmorph.eval.models) in place of the repo's, (3) all RNGs seeded, (4) the storage guard checked for
the output folder before the script starts.

    python -m openmorph.eval.step --bench CHAMMI --dir CHAMMI --script feature_extraction.py \
        --guard-bytes 2e9 -- --root_dir ... --feat_dir ...
    python -m openmorph.eval.step --dir . --code "from CHAMMI.benchmark import run_benchmark; ..."

--min-workers N raises DataLoader num_workers to at least N (the JUMP-CP script uses 0). With
shuffle=False the order is unchanged; the only effect is on the random saturation noise, which
draws from per-worker generators (deterministic given the seed).

--sub OLD NEW (repeatable) replaces text in the script's source before it runs, in memory only (the repo
clone is not changed); OLD must occur exactly once. Used to split JUMP-CP's extraction into one process
per plate (scripts/eval_jump_split.sh).
"""
from __future__ import annotations

import argparse
import os
import random
import runpy
import sys

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
REPO = os.path.join(os.path.dirname(ROOT), "venvs", "refs", "CHAMMI-75", "benchmarks")


def main():
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default=None, help="benchmark folder under benchmarks/ to serve from shards")
    p.add_argument("--dir", required=True, help="working dir, relative to the repo's benchmarks/ folder")
    p.add_argument("--script")
    p.add_argument("--code")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-workers", type=int, default=0)
    p.add_argument("--guard-bytes", type=float, default=1e9)
    p.add_argument("--guard-inodes", type=int, default=20)
    p.add_argument("--sub", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    p.add_argument("--whiten-f64", action="store_true",
                   help="IDR0017 only (D-038): build the control whitening (utils.WhiteningNormalizer) from float64 "
                        "features. In float32, 2048-d features with 832 controls give eigenvalues below -1e-5 and NaN.")
    a = p.parse_args(argv)

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(
        need_bytes=a.guard_bytes, need_inodes=a.guard_inodes, folder="features")

    import numpy as np
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    if a.bench == "CELLPHIE":
        from openmorph.eval import cellphie
        cellphie.install()
    elif a.bench:
        from openmorph.eval import shardfs
        shardfs.install(a.bench)
    from openmorph.eval import models as our_models
    sys.modules["models"] = our_models

    if a.min_workers:
        import torch.utils.data as tud
        _init = tud.DataLoader.__init__

        def init(self, *args, **kw):
            if kw.get("num_workers", 0) < a.min_workers:
                kw["num_workers"] = a.min_workers
            _init(self, *args, **kw)
        tud.DataLoader.__init__ = init

    wd = os.path.join(REPO, a.dir)
    os.chdir(wd)
    sys.path[:0] = [wd, REPO]
    if a.whiten_f64:
        sys.modules.pop("utils", None)
        import utils as repo_utils
        if os.path.dirname(os.path.abspath(repo_utils.__file__)) != os.path.abspath(wd):
            raise SystemExit(f"--whiten-f64: imported {repo_utils.__file__}, expected the utils.py of {wd}")
        _winit = repo_utils.WhiteningNormalizer.__init__

        def winit(self, controls, *args, **kw):
            _winit(self, np.asarray(controls, dtype=np.float64), *args, **kw)
        repo_utils.WhiteningNormalizer.__init__ = winit
        print("[step] --whiten-f64: WhiteningNormalizer fitted in float64", flush=True)
    if a.script:
        sys.argv = [a.script] + rest
        path = os.path.join(wd, a.script)
        if a.sub:
            src = open(path).read()
            for old, new in a.sub:
                n = src.count(old)
                if n != 1:
                    raise SystemExit(f"--sub: {old!r} occurs {n} times in {a.script}, expected 1")
                src = src.replace(old, new)
            exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})
        else:
            runpy.run_path(path, run_name="__main__")
    else:
        exec(compile(a.code, "<step>", "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    main()

"""Convert benchmarks/CELLPHIE/CELLPHIE.pkl (untrusted, project rule 7) into plain arrays + Parquet.

This node cannot create a network namespace (unshare: not permitted), so instead of "unpickle in a
process without network" this tool makes sure no code from the file can run at all:

  scan     reads the pickle opcode stream with pickletools (nothing is executed) and lists every
           global (module.name) the pickle would call. A person reviews that list.
  convert --allow a.b,c.d   (the reviewed list, exact names) refuses if the scan finds any other
           global, then unpickles with an Unpickler whose find_class refuses everything else, and writes
             benchmarks/CELLPHIE/cellphie_arrays.npz   image and soma_mask stacked, (N, ...) each
             benchmarks/CELLPHIE/cellphie_meta.parquet every other column, row order kept
Run both with an empty environment (env -i): no credentials, no HOME.

    env -i PATH=/usr/bin:/bin <venv>/bin/python -I tools/cellphie_convert.py scan
    env -i PATH=/usr/bin:/bin <venv>/bin/python -I tools/cellphie_convert.py convert
"""
from __future__ import annotations

import os
import pickle
import pickletools
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL = os.path.join(ROOT, "benchmarks", "CELLPHIE", "CELLPHIE.pkl")
OUT_NPZ = os.path.join(ROOT, "benchmarks", "CELLPHIE", "cellphie_arrays.npz")
OUT_PQ = os.path.join(ROOT, "benchmarks", "CELLPHIE", "cellphie_meta.parquet")

STR_OPS = ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8", "SHORT_BINSTRING", "BINSTRING", "STRING")
SKIP_OPS = ("FRAME", "MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT")
ALLOW: set = set()   # exact (module, name) pairs; filled from --allow after the scan output was reviewed


def allowed(module, name):
    return (module, name) in ALLOW


def scan():
    """List every global the pickle references. Tracks memoised strings so STACK_GLOBAL is resolved."""
    found, pushes, memo = set(), [], {}
    with open(PKL, "rb") as f:
        for op, arg, _ in pickletools.genops(f):
            n = op.name
            if n in ("FRAME",):
                continue
            if n == "MEMOIZE":
                memo[len(memo)] = pushes[-1] if pushes else None
                continue
            if n in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(arg)] = pushes[-1] if pushes else None
                continue
            if n in ("GET", "BINGET", "LONG_BINGET"):
                pushes = (pushes + [memo.get(int(arg))])[-2:]
                continue
            if n == "GLOBAL":
                found.add(tuple(arg.split(" ", 1)))
            elif n == "STACK_GLOBAL":
                if len(pushes) == 2 and all(isinstance(x, str) for x in pushes):
                    found.add(tuple(pushes))
                else:
                    found.add(("<unresolved>", repr(pushes)))
            pushes = (pushes + [arg if n in STR_OPS else None])[-2:]
    for g in sorted(found):
        print(".".join(g))
    print(f"{len(found)} globals")
    return found


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if not allowed(module, name):
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        return super().find_class(module, name)


def convert():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    with open(PKL, "rb") as f:
        df = Restricted(f).load()
    assert isinstance(df, pd.DataFrame), type(df)
    print(f"[cellphie] {len(df):,} rows, columns {list(df.columns)}")
    arr_cols = [c for c in df.columns if len(df) and isinstance(df[c].iloc[0], np.ndarray)]
    arrays = {c: np.stack(df[c].to_list()) for c in arr_cols}
    for c, v in arrays.items():
        print(f"[cellphie]   {c}: {v.shape} {v.dtype}")
    meta = df.drop(columns=arr_cols).reset_index().rename(columns={"index": "__index__"})
    need = sum(v.nbytes for v in arrays.values()) + 1e8
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=need, need_inodes=2, folder="benchmarks")
    np.savez(OUT_NPZ, **arrays)
    meta.to_parquet(OUT_PQ, index=False)
    print(f"[cellphie] wrote {OUT_NPZ} and {OUT_PQ}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["scan"]:
        scan()
    elif sys.argv[1:2] == ["convert"] and len(sys.argv) == 4 and sys.argv[2] == "--allow":
        ALLOW.update(tuple(g.rsplit(".", 1)) for g in sys.argv[3].split(","))
        missing = sorted(g for g in scan() if g not in ALLOW)
        if missing:
            sys.exit(f"refusing to convert: globals not on the reviewed allowlist: {missing}")
        convert()
    else:
        sys.exit(__doc__)

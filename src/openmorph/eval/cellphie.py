"""Serve the CellPHIE DataFrame from the converted arrays (tools/cellphie_convert.py, D-030) so that the
repo's CellPHIE/dataloader.py (`pd.read_pickle(<datadir>/CELLPHIE.pkl)`) runs unchanged without
unpickling the downloaded file (project rule 7). Same rows, order, index, columns and values;
the array columns hold one (14, 64, 64) uint8 image / (64, 64) bool mask per row, as in the pickle.
"""
from __future__ import annotations

import os

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
D = os.path.join(ROOT, "benchmarks", "CELLPHIE")
COLS = ['image', 'soma_mask', 'AreaShape_Center_X', 'AreaShape_Center_Y', 'AreaShape_Area', 'ObjectNumber', 'FileName_max',
        'label', 'Barcode_Idx', 'Gene', 'ImageNumber', 'UMI', 'mask_bbox', 'Field', 'Time', 'Media', 'Sample', 'OOB_64',
        'x1', 'x2', 'y1', 'y2', 'DATA_DIR', 'train']   # column order of the original pickle


def load_frame():
    import numpy as np
    import pandas as pd
    meta = pd.read_parquet(os.path.join(D, "cellphie_meta.parquet")).set_index("__index__")
    meta.index.name = None
    arr = np.load(os.path.join(D, "cellphie_arrays.npz"))
    for c in ("image", "soma_mask"):
        a = arr[c]
        s = np.empty(len(a), dtype=object)
        s[:] = list(a)
        meta[c] = pd.Series(s, index=meta.index, dtype=object)
    return meta[[c for c in COLS if c in meta.columns]]


def install():
    import pandas as pd
    _rp = pd.read_pickle

    def read_pickle(path, *a, **kw):
        if os.path.basename(os.fspath(path)) == "CELLPHIE.pkl":
            return load_frame()
        return _rp(path, *a, **kw)
    pd.read_pickle = read_pickle

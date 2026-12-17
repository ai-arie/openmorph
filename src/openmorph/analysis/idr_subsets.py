"""IDR0017 effect sizes on image subsets (twin / same_group / neither, D-031 point 5; D-040).

The protocol (benchmarks/IDR0017, early fusion) scores each reagent by the Wasserstein distance between the
control-control and treated-control distance distributions after whitening on the cell line's negative controls.
Its metric is per reagent over whole wells, so the twin split of the test images (meta/twin_groups_small.parquet,
unit = image) needs the effect sizes recomputed with the **treated** images restricted to one group. The negative
controls stay complete in every subset (the same reference for all groups and models). A reagent without treated
images of the group in a cell line gets no row (NaN) and is left out of that cell line's AUROC / recall.

The loop is the repo's `fusion_methods.early_fusion`, written out with the repo's own functions
(`fetch_embeddings_from_metadata`, `WhiteningNormalizer`, `calculate_effect_size`, bins = 100, euclidean) and its
ground truth (`ground_truth.csv`). The whitening is fitted in **float64 for every model** (D-040): in float32 the
eigendecomposition depends on the BLAS thread count (same features, 3 vs default threads: effect sizes differ by up
to ~2 %, correlation 0.99996), so subset scores would not be reproducible. `--verify` scores group `all` and checks
the mean AUROC over the 8 cell lines against the protocol output (features/<run>/idr0017/scores/.../
merged_auc_roc_scores.csv) within the deterministic tolerance of D-031 point 1 (0.5 points).

Writes features/<run>/idr0017/subsets/<group>/dino/early_fusion/<mutation>.csv (Reagent, Effect Size, Ground Truth,
n_treated) through the storage guard.

Usage: python -m openmorph.analysis.idr_subsets --run s_leak --group twin neither same_group [--verify]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
IDR = os.path.join(os.path.dirname(ROOT), "venvs", "refs", "CHAMMI-75", "benchmarks", "IDR0017")
MUTATIONS = ['HCT116-104-004', 'HCT116-104-007', 'HCT116-02-031', 'HCT116-02-006', 'HCT116-02-008', 'HCT116-104-008',
             'HCT116-104-001', 'HCT116-02-030']   # config.yaml of the repo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--group", nargs="+", required=True, choices=["all", "twin", "same_group", "neither"])
    ap.add_argument("--whiten-f32", action="store_true", help="fit the whitening in float32 as the protocol (not reproducible across thread counts)")
    ap.add_argument("--verify", action="store_true", help="also run group 'all' and compare with the protocol output")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--groups", choices=["small", "full"], default="small",
                    help="twin split against the small subset (D-031) or the full training set (D-042; writes subsets_full/)")
    a = ap.parse_args(argv)
    sub = {"small": "subsets", "full": "subsets_full"}[a.groups]

    sys.path[:0] = [IDR]
    import polars as pl
    import utils as U   # the repo's IDR0017/utils.py
    assert os.path.dirname(os.path.abspath(U.__file__)) == IDR, U.__file__
    if not a.whiten_f32:
        _init = U.WhiteningNormalizer.__init__
        U.WhiteningNormalizer.__init__ = lambda self, c, *x, **k: _init(self, np.asarray(c, dtype=np.float64), *x, **k)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard

    feat = os.path.join(ROOT, "features", a.run, "idr0017")
    md = pl.read_csv(os.path.join(ROOT, "benchmarks", "idr0017", "idr0017_meta.csv"))
    gt = pl.read_csv(os.path.join(IDR, "ground_truth.csv"))
    gt_names = set(gt["matched_drug_name"].to_list())
    reagents = md.filter(pl.col("experiment.control") != "negative control")["experiment.reagent"].unique().to_list()
    tw = pd.read_parquet(os.path.join(ROOT, "meta", f"twin_groups_{a.groups}.parquet"))
    tw = tw[tw.benchmark == "idr0017"]
    gmap = pl.DataFrame({"imaging.multi_channel_id": tw["item"].astype(str).tolist(), "twin_group": tw["group"].tolist()})
    md = md.join(gmap, on="imaging.multi_channel_id", how="left")
    groups = list(a.group) + (["all"] if a.verify and "all" not in a.group else [])

    def one(group, mutation):
        out = os.path.join(feat, sub, group, "dino", "early_fusion", f"{mutation}.csv")
        if os.path.exists(out):
            return f"{group} {mutation}: exists"
        m = md.filter((pl.col("biology.cell_line") == mutation) & (pl.col("imaging.channel_type") == "nucleus"))
        ctrl = m.filter(pl.col("experiment.control") == "negative control")
        cf = np.array(list(U.fetch_embeddings_from_metadata(feat, ctrl, model_name="dino").values()))
        norm = U.WhiteningNormalizer(cf)
        treated = m if group == "all" else m.filter(pl.col("twin_group") == group)
        rows = []
        for r in reagents:
            rm = treated.filter(pl.col("experiment.reagent") == r)
            if gt_names.__contains__(r):
                g = int(gt.filter(pl.col("matched_drug_name") == r).select(mutation).to_numpy().flatten()[0])
            else:
                g = 0
            if rm.height == 0:
                rows.append((r, np.nan, g, 0))
                continue
            tf = np.array(list(U.fetch_embeddings_from_metadata(feat, rm, model_name="dino").values()))
            es, _ = U.calculate_effect_size(control=cf, treated=tf, bins=100, normalizer=norm, plot_save_dir=None,
                                            distance_matrix="euclidean")
            rows.append((r, float(np.mean([es])), g, len(tf)))
        Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=1e6, need_inodes=1, folder="features")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.DataFrame(rows, columns=["Reagent", "Effect Size", "Ground Truth", "n_treated"]).to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        return f"{group} {mutation}: {sum(1 for x in rows if x[3] > 0)} of {len(rows)} reagents with treated images"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for msg in ex.map(lambda gm: one(*gm), [(g, m) for g in groups for m in MUTATIONS]):
            print(f"[idr_subsets] {a.run} {msg} ({time.time() - t0:.0f} s)", flush=True)

    if a.verify:
        from sklearn.metrics import roc_auc_score
        mine, prot = [], []
        for m in MUTATIONS:
            # row order follows polars' unique(), which differs between runs: align by reagent
            t = pd.read_csv(os.path.join(feat, sub, "all", "dino", "early_fusion", f"{m}.csv")).sort_values("Reagent")
            r = pd.read_csv(os.path.join(feat, "scores", "dino", "early_fusion", f"{m}.csv")).sort_values("Reagent")
            assert (t.Reagent.to_numpy() == r.Reagent.to_numpy()).all() and (t["Ground Truth"].to_numpy() == r["Ground Truth"].to_numpy()).all(), m
            mine.append(roc_auc_score(t["Ground Truth"], t["Effect Size"]))
            prot.append(roc_auc_score(r["Ground Truth"], r["Effect Size"]))
        d = 100 * (np.mean(mine) - np.mean(prot))
        print(f"[idr_subsets] verify {a.run}: mean AUROC group 'all' {100 * np.mean(mine):.2f} vs protocol "
              f"{100 * np.mean(prot):.2f} (diff {d:+.2f}; largest cell-line diff "
              f"{100 * np.max(np.abs(np.array(mine) - np.array(prot))):.2f})", flush=True)
        if abs(d) > 0.5:
            raise SystemExit("group 'all' is outside the 0.5-point tolerance of the protocol")

if __name__ == "__main__":
    main()

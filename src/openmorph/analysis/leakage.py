"""Leakage analysis of D-031 point 5: contrasts between the matched small-subset arms, paired bootstrap,
difference in differences on twin vs no-twin test items.

Runs (features/<run>/...):  s_leak (leak arm), s_small_clean + s_small_clean_s1 (clean arm, two seeds),
s_small_refill (clean list + non-twin refill). Contrasts per endpoint:
    T = s_leak - mean(clean)          total
    P = s_leak - s_small_refill       twin effect (primary)
    D = s_small_refill - mean(clean)  data amount
    N = |clean_s0 - clean_s1|         noise; a contrast below ~2 N is "not distinguishable from run-to-run variation"
Twin split (meta/twin_groups_small.parquet, computed 11-11 before any clean-arm number): for endpoints with item
groups, DiD = contrast on twin items - contrast on "neither" items (and - "same_group" items, reported too).

Statistics: paired bootstrap (the same resampled units for every run), 2,000 resamples, seed 0, percentile 95 %
intervals. Resampling unit per endpoint (D-031 "split unit"):
    CHAMMI-WTC field (Plate|Well|FOV) | CHAMMI-HPA antibody | CHAMMI-CP plate | HPAv23 antibody
    IDR0017 reagent (*) | JUMP-CP1 compound (*) | CellPHIE gene (*) | RBC-MC cell (*)
(*) the protocol's metric is computed over these items; plate-level resampling would need the whole protocol per
resample (IDR0017: ~10 min each). RBC-MC has no patient/sample id in its outputs. Stated with the result.
Classifier-based endpoints (HPAv23) use every seed present in all runs (protocol number = seed 0; contrasts =
seed mean); missing seeds are reported.

Every endpoint is first recomputed from per-item outputs and checked against the protocol's own result file
(`check` column, |diff| < 1e-6 unless noted). Endpoints:
    CHAMMI-WTC/HPA/CP sub-scores (1-NN, l2, as benchmarks/CHAMMI/evaluation.py; generalization tasks only:
    WTC Task_two; HPA mean of Task_two/three; CP mean of Task_two/three/four), CHAMMI score = their mean (no
    bootstrap of the mean over sub-scores is needed for the contrasts, but it is reported);
    HPAv23 macro AP (all_unique_cats; challenge cats as well); IDR0017 AUROC / R@100 / R@50;
    JUMP-CP1 mean mAP (non-active = 0); CellPHIE LR AUC; RBC-MC overall accuracy.
IDR0017 has twin groups too, but its metric is per reagent over whole wells, so a twin/neither split needs the
scoring re-run on image subsets (`--idr-subsets`, not implemented yet; reported as missing).

Usage
    python -m openmorph.analysis.leakage --check s_leak ref_morphem          # recompute + compare with protocol files
    python -m openmorph.analysis.leakage --pair s_leak ref_morphem            # dry run of the machinery (A - B)
    python -m openmorph.analysis.leakage                                      # the D-031 contrasts (needs all 4 arms)
Writes meta/leakage/<name>.parquet and .md through the storage guard.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
REPO = os.path.join(os.path.dirname(ROOT), "venvs", "refs", "CHAMMI-75", "benchmarks")
B = os.path.join(ROOT, "benchmarks")
F = os.path.join(ROOT, "features")
ARMS = {"leak": "s_leak", "clean0": "s_small_clean", "clean1": "s_small_clean_s1", "refill": "s_small_refill"}
GROUPS = ("twin", "same_group", "neither")
# D-042: which twin split. "small" = against the published small subset (D-031, what s_leak saw; default);
# "full" = against the full training set (what the released MorphEm saw; meta/twin_groups_full.parquet,
# IDR0017 subsets under features/<run>/idr0017/subsets_full/).
GROUPSET = os.environ.get("OM_GROUPSET", "small")
SUBSETS_DIR = {"small": "subsets", "full": "subsets_full"}


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- endpoint model
class Part:
    """Rows of one test set (one task / mutation / experiment): unit id and group per row, payload per run."""

    def __init__(self, name, units, groups=None):
        self.name = name
        self.units = np.asarray(units).astype(str)
        self.groups = None if groups is None else np.asarray(groups, dtype=object)
        self.payload = {}          # run -> dict of arrays (or list of dicts, one per seed)


class Endpoint:
    """metric(run_payload, weights) -> float, where weights = multiplicity per row (bootstrap) or ones."""

    def __init__(self, name, parts, metric, unit_name, ref=None, note=""):
        self.name, self.parts, self.metric, self.unit_name, self.ref, self.note = name, parts, metric, unit_name, ref, note

    def value(self, run, wparts, mask=None):
        vals = []
        for part, w in zip(self.parts, wparts):
            w = w if mask is None else w * mask[part.name]
            pl = part.payload[run]
            seeds = pl if isinstance(pl, list) else [pl]
            v = [self.metric(s, w) for s in seeds]
            v = [x for x in v if x is not None and np.isfinite(x)]
            if v:
                vals.append(float(np.mean(v)))
        return float(np.mean(vals)) if vals else np.nan


# ----------------------------------------------------------------------------------------------- metrics
def macro_f1(pl, w):
    t, p = pl["true"], pl["pred"]
    L = int(max(t.max(), p.max())) + 1
    tc = np.bincount(t, weights=w, minlength=L)
    pc = np.bincount(p, weights=w, minlength=L)
    tp = np.bincount(t, weights=w * (t == p), minlength=L)
    present = tc > 0
    if not present.any():
        return None
    return float(np.mean(2 * tp[present] / (tc[present] + pc[present])))


def accuracy(pl, w):
    s = w.sum()
    return None if s == 0 else float((w * (pl["true"] == pl["pred"])).sum() / s)


def weighted_ap(yo, order, w):
    """AP of one category with row weights; `order` = rows sorted by descending score (stable), yo = labels in that order."""
    wo = w[order]
    pos = (wo * yo).sum()
    if pos == 0 or (wo * (1 - yo)).sum() == 0:
        return None
    tp = np.cumsum(wo * yo)
    fp = np.cumsum(wo * (1 - yo))
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float((wo * yo * prec).sum() / pos)


def macro_ap(pl, w):
    aps = [weighted_ap(pl["yo"][:, j], pl["order"][:, j], w) for j in range(pl["yo"].shape[1])]
    aps = [a for a in aps if a is not None]
    return float(np.mean(aps)) if aps else None


def weighted_auc(pl, w):
    from sklearn.metrics import roc_auc_score
    y = pl["true"]
    keep = w > 0
    if len(np.unique(y[keep])) < 2:
        return None
    return float(roc_auc_score(y[keep], pl["score"][keep], sample_weight=w[keep]))


def recall_at(k):
    def f(pl, w):
        rows = np.repeat(np.arange(len(w)), w.astype(int))
        if len(rows) == 0:
            return None
        y, s = pl["true"][rows], pl["score"][rows]
        order = np.argsort(-s, kind="stable")
        tot = y.sum()
        return float(y[order[:k]].sum() / tot) if tot > 0 else 0.0
    return f


def weighted_mean(key):
    def f(pl, w):
        s = w.sum()
        return None if s == 0 else float((w * pl[key]).sum() / s)
    return f


# ----------------------------------------------------------------------------------------------- loaders
def twin_groups(bench):
    t = pd.read_parquet(os.path.join(ROOT, "meta", f"twin_groups_{GROUPSET}.parquet"))
    t = t[t.benchmark == bench]
    return dict(zip(t["item"].astype(str), t["group"]))


def chammi_predictions(run, ds):
    """1-NN (faiss flat L2, CPU) per task exactly as benchmarks/CHAMMI/evaluation.py; returns {task: (rows, true, pred)}."""
    import faiss
    feats = np.load(os.path.join(F, run, "CHAMMI", ds, "pretrained_vit_features.npy"))
    df = pd.read_csv(os.path.join(B, "CHAMMI", ds, "enriched_meta.csv"), low_memory=False)
    leave_out, lo_label = {"Allen": (None, None), "HPA": ("Task_three", "cell_type"), "CP": ("Task_four", "Plate")}[ds]
    tasks = sorted([t for t in df.train_test_split.unique() if t != "Train"],
                   key=lambda x: {"Task_one": 1, "Task_two": 2, "Task_three": 3, "Task_four": 4}[x])
    target = list(df.Label.unique())
    enc = df.Label.map({v: i for i, v in enumerate(target)}).to_numpy()
    train = np.where(df.train_test_split == "Train")[0]

    def knn(tr, te):
        idx = faiss.IndexFlatL2(feats.shape[1])
        idx.add(feats[tr].astype(np.float32))
        _, nn = idx.search(feats[te].astype(np.float32), 1)
        return enc[tr][nn[:, 0]]
    out = {}
    for task in tasks:
        if task != leave_out:
            te = np.where(df[task])[0]
            out[task] = (te, enc[te], knn(train, te))
        else:
            dt = df[df[leave_out]]
            rows, preds = [], []
            for g in list(dt[lo_label].unique()):
                gi = dt[dt[lo_label] == g].index.values
                oi = dt[dt[lo_label] != g].index.values
                rows.append(gi)
                preds.append(knn(np.concatenate((train, oi)), gi))
            rows = np.concatenate(rows)
            out[task] = (rows, enc[rows], np.concatenate(preds))
    return df, out


def load_chammi(runs):
    eps, refs = [], {}
    spec = {"Allen": ("CHAMMI-WTC", ["Task_two"], "field"), "HPA": ("CHAMMI-HPA", ["Task_two", "Task_three"], "antibody"),
            "CP": ("CHAMMI-CP", ["Task_two", "Task_three", "Task_four"], "plate")}
    for ds, (bench, tasks, unit_name) in spec.items():
        parts = None
        for run in runs:
            df, pr = chammi_predictions(run, ds)
            if parts is None:
                if ds == "Allen":
                    unit = df.PlateId.astype(str) + "|" + df.WellId.astype(str) + "|" + df.FOVId.astype(str)
                    item = df.CellId.astype(str)
                elif ds == "HPA":
                    unit = "HPA" + df.ID.astype(str).str.split("_").str[0].str.zfill(6)
                    item = df.ID.astype(str)
                else:
                    unit = df.Plate.astype(str)
                    item = None
                gmap = twin_groups(bench) if item is not None else None
                parts = []
                for t in tasks:
                    rows = pr[t][0]
                    g = None if gmap is None else item.iloc[rows].map(gmap).fillna("missing").to_numpy()
                    p = Part(f"{bench}:{t}", unit.iloc[rows].to_numpy(), g)
                    p.rows = rows
                    parts.append(p)
            for p, t in zip(parts, tasks):
                rows, tr, pd_ = pr[t]
                assert (rows == p.rows).all()
                p.payload[run] = {"true": tr, "pred": pd_}
            res = pd.read_csv(os.path.join(F, run, "CHAMMI", "scores", "knn_l2_full_results.csv"))
            refs[(bench, run)] = float(res[(res.dataset == ds) & res.task.isin(tasks)].f1_score_macro.mean())
        eps.append(Endpoint(f"{bench} sub-score (macro-F1)", parts, macro_f1, unit_name))
    return eps, refs


def load_hpav23(runs, cats):
    sys.path.insert(0, os.path.join(REPO, "HPAv23"))
    import torch
    cwd = os.getcwd()
    os.chdir(os.path.join(REPO, "HPAv23"))      # the module reads annotations/*.tsv at import time
    try:
        from train_classification import filter_classes, UNIQUE_CATS, CHALLENGE_CATS
    finally:
        os.chdir(cwd)
    uc = UNIQUE_CATS if cats == "all_unique_cats" else CHALLENGE_CATS
    test_ab = set(pd.read_csv(os.path.join(REPO, "HPAv23", "annotations", "test_antibodies.txt"), header=None)[0])
    gmap = twin_groups("HPAv23")
    part, refs, seeds_all = None, {}, None
    for run in runs:
        folder = os.path.join(F, run, "HPAv23")
        pth = os.path.join(folder, "all_features.pth")
        if os.path.exists(pth):
            df = pd.DataFrame(torch.load(pth, map_location="cpu", weights_only=False)[0])
        else:   # D-087: slim copy without the embeddings; the benchmark script writes the same cell table here
            df = pd.read_csv(os.path.join(folder, "metadata.csv"), index_col=0)
        df.loc[df["locations"].isna(), "locations"] = "Negative"
        df, _ = filter_classes(df, np.zeros(len(df)), unique_cats=uc)
        te = df[df.antibody.isin(test_ab)].reset_index(drop=True)
        seeds = sorted(int(p.rsplit("_", 1)[1]) for p in glob.glob(os.path.join(folder, "classification", f"multiclass_{cats}_seed_*")))
        seeds_all = seeds if seeds_all is None else sorted(set(seeds_all) & set(seeds))
        if part is None:
            item = (te.if_plate_id.astype(str) + "_" + te.position.astype(str) + "_" + te["sample"].astype(str) + "_"
                    + te.cell_id.astype("Int64").astype(str))
            part = Part(f"HPAv23:{cats}", te.antibody.to_numpy(), item.map(gmap).fillna("missing").to_numpy())
            part.n = len(te)
        per_seed = {}
        for s in seeds:
            d = os.path.join(folder, "classification", f"multiclass_{cats}_seed_{s}")
            p = pd.read_csv(os.path.join(d, "test_preds.csv"))
            assert len(p) == part.n, f"{run} seed {s}: {len(p)} predictions for {part.n} test cells"
            cs = [c for c in uc if p[c + "_true"].sum() > 0]
            y = p[[c + "_true" for c in cs]].to_numpy().astype(float)
            sc = p[[c + "_pred" for c in cs]].to_numpy()
            order = np.argsort(-sc, axis=0, kind="stable")
            per_seed[s] = {"yo": np.take_along_axis(y, order, axis=0), "order": order}
            m = pd.read_csv(os.path.join(d, "test_metrics.csv"))
            refs[(f"HPAv23 {cats}", run, s)] = float(m.loc[m.Category == "Overall", "Average Precision"].iloc[0])
        part.payload[run] = per_seed
    for run in runs:
        part.payload[run] = [part.payload[run][s] for s in seeds_all]
    ep = Endpoint(f"HPAv23 macro AP ({cats})", [part], macro_ap, "antibody", note=f"seeds {seeds_all}")
    ep.seeds = seeds_all
    return ep, refs


def load_idr(runs):
    eps, refs = [], {}
    sub = {"ref_meta_vitl": "scores"}
    for metric_name, fn, fname in [("AUROC", weighted_auc, "auc_roc"), ("R@100", recall_at(100), "recall_100"),
                                   ("R@50", recall_at(50), "recall_50")]:
        parts = None
        for run in runs:
            d = os.path.join(F, run, "idr0017", sub.get(run, "scores"), "dino", "early_fusion")
            muts = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, "HCT116-*.csv")))
            if parts is None:
                parts = []
                for m in muts:
                    t = pd.read_csv(os.path.join(d, m + ".csv")).sort_values("Reagent", kind="stable")
                    parts.append(Part(f"idr0017:{m}", t.Reagent.astype(str).to_numpy()))
            for p in parts:
                t = pd.read_csv(os.path.join(d, p.name.split(":")[1] + ".csv")).sort_values("Reagent", kind="stable")
                assert (t.Reagent.astype(str).to_numpy() == p.units).all()
                p.payload[run] = {"true": t["Ground Truth"].to_numpy(), "score": t["Effect Size"].to_numpy(float)}
            mf = pd.read_csv(os.path.join(d, f"merged_{fname}_scores.csv"))
            refs[(f"IDR0017 {metric_name}", run)] = float(mf.iloc[-1, 1])
        eps.append(Endpoint(f"IDR0017 {metric_name}", parts, fn, "reagent"))
    return eps, refs


def load_idr_groups(runs):
    """IDR0017 AUROC per image group (openmorph.analysis.idr_subsets): treated images restricted to twin /
    same_group / neither, controls complete. Rows = (reagent, group) with treated images of that group; each group
    is scored on its own rows only (no 'all' subset: the rows of different groups are different scorings)."""
    parts = None
    for run in runs:
        tabs = {}
        for g in GROUPS:
            d = os.path.join(F, run, "idr0017", SUBSETS_DIR[GROUPSET], g, "dino", "early_fusion")
            for p in sorted(glob.glob(os.path.join(d, "HCT116-*.csv"))):
                t = pd.read_csv(p).sort_values("Reagent", kind="stable")
                tabs.setdefault(os.path.basename(p)[:-4], []).append(t.assign(group=g))
        if parts is None:
            parts = []
            for m in sorted(tabs):
                t = pd.concat(tabs[m]).dropna(subset=["Effect Size"])
                p = Part(f"idr0017-groups:{m}", t.Reagent.astype(str).to_numpy(), t.group.to_numpy())
                p.key = list(zip(t.Reagent.astype(str), t.group))
                parts.append(p)
        for p in parts:
            t = pd.concat(tabs[p.name.split(":")[1]]).dropna(subset=["Effect Size"])
            assert list(zip(t.Reagent.astype(str), t.group)) == p.key, f"{run}: other reagent rows than the first run"
            p.payload[run] = {"true": t["Ground Truth"].to_numpy(), "score": t["Effect Size"].to_numpy(float)}
    ep = Endpoint("IDR0017 AUROC by image group", parts, weighted_auc, "reagent",
                  note="treated images of one group, all controls; reagents without treated images of the group dropped")
    ep.groups_only = True
    return ep


def load_jump(runs):
    part, refs = None, {}
    for run in runs:
        d = glob.glob(os.path.join(F, run, "Jump-CP", "scores", "*"))[0]
        t = pd.read_csv(os.path.join(d, "phenotypic_activity_map.csv"))
        if part is None:
            part = Part("jump", t.Metadata_broad_sample.astype(str).to_numpy())
        assert (t.Metadata_broad_sample.astype(str).to_numpy() == part.units).all()
        part.payload[run] = {"v": t.mean_average_precision.to_numpy() * t.below_corrected_p.to_numpy()}
        r = pd.read_csv(os.path.join(d, "phenotypic_activity_result.csv"))
        refs[("JUMP-CP1 mAP", run)] = float(r["mean mAP (all - non-active = 0)"].iloc[0])
    return Endpoint("JUMP-CP1 mAP", [part], weighted_mean("v"), "compound",
                    note="activity flags (FDR over all compounds) kept fixed per resample"), refs


def load_cellphie(runs):
    part, refs = None, {}
    for run in runs:
        t = pd.read_csv(os.path.join(F, run, "CELLPHIE", "binary_classification_logistic_regression_results.csv"))
        g = t[t.iloc[:, 0].notna() & t["auc"].notna()]
        if part is None:
            part = Part("cellphie", g.iloc[:, 0].astype(str).to_numpy())
        assert (g.iloc[:, 0].astype(str).to_numpy() == part.units).all()
        part.payload[run] = {"v": g["auc"].to_numpy(float)}
        refs[("CellPHIE LR AUC", run)] = float(t["avg_auc"].dropna().iloc[0])
    return Endpoint("CellPHIE LR AUC", [part], weighted_mean("v"), "gene"), refs


def load_rbc(runs):
    import pickle
    sys.path.insert(0, os.path.join(REPO, "RBC-MC"))
    from regression import extract_data, train_logistic_regression
    from sklearn.preprocessing import LabelEncoder
    parts, refs = None, {}
    for run in runs:
        with open(os.path.join(F, run, "rbc-mc", "embeddings.pkl"), "rb") as f:   # our own output file
            emb = pickle.load(f)
        # run_cross_dataset_classification excludes "Undecidable" by default
        Xs, ys = extract_data(emb, "Swiss", exclude_classes=["Undecidable"])
        Xc, yc = extract_data(emb, "Canadian", exclude_classes=["Undecidable"])
        le = LabelEncoder().fit(np.unique(np.concatenate([ys, yc])))
        r1 = train_logistic_regression(Xc, yc, Xs, ys, le)
        r2 = train_logistic_regression(Xs, ys, Xc, yc, le)
        if parts is None:
            parts = [Part("rbc:exp1_test_swiss", [f"s{i}" for i in range(len(ys))]),
                     Part("rbc:exp2_test_canadian", [f"c{i}" for i in range(len(yc))])]
        parts[0].payload[run] = {"true": le.transform(ys), "pred": r1["predictions"]}
        parts[1].payload[run] = {"true": le.transform(yc), "pred": r2["predictions"]}
        res = pd.read_csv(os.path.join(F, run, "rbc-mc", "scores", "classification_results.csv"))
        refs[("RBC-MC accuracy", run)] = float(res.Overall_Accuracy.iloc[0])
    return Endpoint("RBC-MC accuracy", parts, accuracy, "cell", note="no patient/sample id in the outputs"), refs


DONE_FILE = {   # a benchmark counts as finished for a run when this file exists (relative to features/<run>/)
    "chammi": "CHAMMI/scores/knn_l2_full_results.csv",
    "hpav23": "HPAv23/classification/multiclass_all_unique_cats_seed_0/test_preds.csv",
    "idr": "idr0017/scores/dino/early_fusion/merged_auc_roc_scores.csv",
    "jump": "Jump-CP/scores/*/phenotypic_activity_result.csv",
    "cellphie": "CELLPHIE/binary_classification_logistic_regression_results.csv",
    "rbc": "rbc-mc/scores/classification_results.csv",
    "idr_groups": "idr0017/subsets/neither/dino/early_fusion/HCT116-02-030.csv",
}


def load_all(runs, only=None, strict=True):
    """strict: every run must have every benchmark (contrasts). Otherwise (--check) a benchmark is loaded for the
    runs that have it, and skipped runs are reported."""
    eps, refs, skipped = [], {}, []

    def want(n):
        return only is None or any(o.lower() in n.lower() for o in only)

    def have(b):
        ok = [r for r in runs if glob.glob(os.path.join(F, r, DONE_FILE[b]))]
        miss = [r for r in runs if r not in ok]
        if miss and strict and b != "idr_groups":   # D-076: the IDR twin split is optional (skipped, reported)
            raise SystemExit(f"{b}: no finished outputs for {miss}")
        skipped.extend((b, r) for r in miss)
        return ok
    if want("chammi") and (rs := have("chammi")):
        e, r = load_chammi(rs); eps += e; refs.update(r)
    if want("hpav23") and (rs := have("hpav23")):
        for cats in ["all_unique_cats", "challenge_cats"]:
            e, r = load_hpav23(rs, cats); eps.append(e); refs.update(r)
    if want("idr") and (rs := have("idr")):
        e, r = load_idr(rs); eps += e; refs.update(r)
    if want("idr") and len(rs := have("idr_groups")) == len(runs):
        eps.append(load_idr_groups(rs))
    if want("jump") and (rs := have("jump")):
        e, r = load_jump(rs); eps.append(e); refs.update(r)
    if want("cellphie") and (rs := have("cellphie")):
        e, r = load_cellphie(rs); eps.append(e); refs.update(r)
    if want("rbc") and (rs := have("rbc")):
        e, r = load_rbc(rs); eps.append(e); refs.update(r)
    for b, r in skipped:
        print(f"[leakage] skipped {b} for {r}: not finished", flush=True)
    return eps, refs


# ----------------------------------------------------------------------------------------------- bootstrap
def unit_weights(ep, n_boot, seed):
    """Paired bootstrap: per resample, multiplicity of every unit (shared across parts and runs) -> row weights."""
    units = np.unique(np.concatenate([p.units for p in ep.parts]))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(units), size=(n_boot, len(units)))
    counts = np.zeros((n_boot, len(units)), np.int32)
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=len(units))
    pos = [np.searchsorted(units, p.units) for p in ep.parts]
    for b in range(n_boot):
        yield [counts[b][ix].astype(float) for ix in pos]


def group_masks(ep):
    if any(p.groups is None for p in ep.parts):
        return None
    return {g: {p.name: (p.groups == g).astype(float) for p in ep.parts} for g in GROUPS}


def evaluate(ep, contrasts, n_boot=2000, seed=0):
    """contrasts: {name: {run: coef}} (linear in run values). Returns rows: point, 95 % CI, for all and per group."""
    runs = sorted({r for c in contrasts.values() for r in c})
    ones = [np.ones(len(p.units)) for p in ep.parts]
    gm = group_masks(ep)
    subsets = ({} if getattr(ep, "groups_only", False) else {"all": None}) | ({g: gm[g] for g in GROUPS} if gm else {})

    def contrast_values(w):
        out = {}
        for sname, mask in subsets.items():
            v = {r: ep.value(r, w, mask) for r in runs}
            for cname, coef in contrasts.items():
                out[(cname, sname)] = sum(c * v[r] for r, c in coef.items())
            for r in runs:
                out[(f"value:{r}", sname)] = v[r]
        return out
    point = contrast_values(ones)
    boots = {k: [] for k in point}
    for w in unit_weights(ep, n_boot, seed):
        cv = contrast_values(w)
        for k in point:
            boots[k].append(cv[k])
    rows = []
    for (cname, sname), pv in point.items():
        bv = np.array(boots[(cname, sname)], float)
        rows.append({"endpoint": ep.name, "unit": ep.unit_name, "contrast": cname, "subset": sname,
                     "point": 100 * pv, "lo": 100 * np.nanpercentile(bv, 2.5), "hi": 100 * np.nanpercentile(bv, 97.5),
                     "n_units": len(np.unique(np.concatenate([p.units for p in ep.parts]))), "note": ep.note})
    if gm:   # difference in differences, bootstrapped with the same resamples
        for cname in contrasts:
            for other in ("neither", "same_group"):
                pv = point[(cname, "twin")] - point[(cname, other)]
                bv = np.array(boots[(cname, "twin")], float) - np.array(boots[(cname, other)], float)
                rows.append({"endpoint": ep.name, "unit": ep.unit_name, "contrast": cname, "subset": f"DiD twin-{other}",
                             "point": 100 * pv, "lo": 100 * np.nanpercentile(bv, 2.5), "hi": 100 * np.nanpercentile(bv, 97.5),
                             "n_units": rows[0]["n_units"], "note": ep.note})
        for g in GROUPS:
            n = int(sum(m.sum() for m in gm[g].values()))
            rows.append({"endpoint": ep.name, "unit": ep.unit_name, "contrast": "n_items", "subset": g, "point": n,
                         "lo": np.nan, "hi": np.nan, "n_units": rows[0]["n_units"], "note": ep.note})
    return rows


# ----------------------------------------------------------------------------------------------- main
def write(name, df, meta):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    out = os.path.join(ROOT, "meta", "leakage")
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=20e6, need_inodes=3, folder="meta")
    os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, f"{name}.parquet"), index=False)
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out, f"{name}.md"), "w") as f:
        f.write(f"# {name}\n\n```\n{json.dumps(meta, indent=1)}\n```\n\n")
        f.write("```\n" + df.to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\n```\n")
    print(f"[leakage] wrote meta/leakage/{name}.parquet/.md/.json", flush=True)


def input_hashes(runs):
    h = {f"twin_groups_{GROUPSET}.parquet": sha16(os.path.join(ROOT, "meta", f"twin_groups_{GROUPSET}.parquet")),
         "leakage.py": sha16(os.path.abspath(__file__))}
    for r in runs:
        for p in sorted(glob.glob(os.path.join(F, r, "*", "eval_meta.json"))):
            h[os.path.relpath(p, F)] = sha16(p)
    return h


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", nargs="+", metavar="RUN", help="recompute endpoints from per-item outputs, compare with protocol files")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"), help="A - B with the paired bootstrap (machinery dry run)")
    ap.add_argument("--vs", nargs="+", metavar="RUN",
                    help="D-076: A B1 [B2 ...] -> A - mean(B*), paired bootstrap; with >= 2 B runs also the B seed "
                         "pairs and the pooled run-to-run SD (inside_2se uses SE = sigma * sqrt(1/n_A + 1/n_B), n_A = 1)")
    ap.add_argument("--only", nargs="*", help="endpoint name filters (chammi, hpav23, idr, jump, cellphie, rbc)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name")
    ap.add_argument("--groups", choices=["small", "full"], default="small",
                    help="twin split against the small subset (D-031) or the full training set (D-042, MorphEm)")
    ap.add_argument("--seeds", action="store_true",
                    help="D-042 extended mode: each arm = mean of all its seeds present; pooled run-to-run noise")
    ap.add_argument("--full-set", action="store_true",
                    help="D-060 (post hoc): full-set runs, T = s_full_leak - mean(s_clean, s_clean_s1, s_clean_s3); "
                         "pooled noise from all clean seed pairs; use with --groups full")
    ap.add_argument("--vitb", action="store_true",
                    help="D-084: the --seeds machinery on the ViT-B small-subset runs (D-079 2 x 2): "
                         "T = mean(b_small_leak, b_small_leak_s1) - mean(b_small_clean, b_small_clean_s1); no refill arm")
    a = ap.parse_args(argv)
    global GROUPSET
    GROUPSET = a.groups
    DONE_FILE["idr_groups"] = f"idr0017/{SUBSETS_DIR[GROUPSET]}/neither/dino/early_fusion/HCT116-02-030.csv"
    t0 = time.time()

    if a.check:
        eps, refs = load_all(a.check, a.only, strict=False)
        rows = []
        for ep in eps:
            ones = [np.ones(len(p.units)) for p in ep.parts]
            for r in [r for r in a.check if r in ep.parts[0].payload]:
                v = ep.value(r, ones)
                ref = [val for k, val in refs.items() if k[1] == r and ep.name.startswith(k[0].split(" (")[0].split(" sub")[0])
                       and (len(k) == 2 or k[2] == 0)]
                if ep.name.startswith("HPAv23"):
                    seeds = ep.seeds
                    ref_all = [refs[(f"HPAv23 {ep.name.split('(')[1][:-1]}", r, s)] for s in seeds]
                    ref = [float(np.mean(ref_all))]
                rows.append({"endpoint": ep.name, "run": r, "recomputed": 100 * v,
                             "protocol": 100 * ref[0] if ref else np.nan,
                             "diff": 100 * (v - ref[0]) if ref else np.nan, "note": ep.note})
        df = pd.DataFrame(rows)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        write(a.name or "check_" + "_".join(a.check), df, {"mode": "check", "runs": a.check, "inputs": input_hashes(a.check),
                                                            "seconds": round(time.time() - t0)})
        return

    seed_pairs = []
    if a.vs:
        A, Bs = a.vs[0], a.vs[1:]
        if not Bs:
            raise SystemExit("--vs needs A and at least one B")
        runs = [A] + Bs
        arm_runs = {"A": [A], "B": Bs}
        contrasts = {"A-meanB": {A: 1, **{b: -1 / len(Bs) for b in Bs}}}
        for i in range(len(Bs)):
            for j in range(i + 1, len(Bs)):
                nm = f"N_signed_B_{Bs[i]}-{Bs[j]}"
                contrasts[nm] = {Bs[i]: 1, Bs[j]: -1}
                seed_pairs.append(nm)
    elif a.pair:
        A, Bn = a.pair
        runs = [A, Bn]
        contrasts = {f"{A}-{Bn}": {A: 1, Bn: -1}}
    elif a.seeds or a.full_set or a.vitb:
        # D-042 (decided 2026-11-14 before any second-seed number of the leak or refill arm existed): every arm is
        # the mean over its seeds present; noise = pooled run-to-run SD from all seed pairs (sigma^2 = mean(d^2)/2);
        # a contrast is "inside run-to-run variation" if |contrast| < 2 SE, SE = sigma * sqrt(1/n_a + 1/n_b).
        # D-060 (--full-set, post hoc): the same machinery on the full-set runs; only T, no refill arm. With three
        # clean seeds the three pairs share runs, so the pooled sigma is a rough estimate (stated with the result).
        if a.full_set:
            arm_runs = {"leak": ["s_full_leak"], "clean": ["s_clean", "s_clean_s1", "s_clean_s3"]}
        elif a.vitb:
            arm_runs = {"leak": ["b_small_leak", "b_small_leak_s1"], "clean": ["b_small_clean", "b_small_clean_s1"]}
        else:
            arm_runs = {"leak": ["s_leak", "s_leak_s1"], "clean": ["s_small_clean", "s_small_clean_s1"],
                        "refill": ["s_small_refill", "s_small_refill_s1"]}
        arm_runs = {k: [r for r in v if os.path.isdir(os.path.join(F, r))] for k, v in arm_runs.items()}
        if not all(arm_runs.values()):
            raise SystemExit(f"each arm needs at least one run with outputs: {arm_runs}")
        mean = lambda k, c: {r: c / len(arm_runs[k]) for r in arm_runs[k]}
        add = lambda *ds: {r: sum(d.get(r, 0) for d in ds) for d in ds for r in d}
        if a.full_set or a.vitb:
            contrasts = {"T": add(mean("leak", 1), mean("clean", -1))}
        else:
            L, Cl, R = mean("leak", 1), mean("clean", -1), mean("refill", -1)
            contrasts = {"T": add(L, Cl), "P": add(L, R), "D": add(mean("refill", 1), Cl)}
        for k, v in arm_runs.items():
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    nm = f"N_signed_{k}" if len(v) == 2 else f"N_signed_{k}_{v[i]}-{v[j]}"
                    contrasts[nm] = {v[i]: 1, v[j]: -1}
                    seed_pairs.append(nm)
        runs = sorted({r for v in arm_runs.values() for r in v})
    else:
        runs = list(ARMS.values())
        missing = [r for r in runs if not os.path.isdir(os.path.join(F, r))]
        if missing:
            raise SystemExit(f"runs without outputs: {missing} (the D-031 contrasts need all four arms)")
        L, C0, C1, R = ARMS["leak"], ARMS["clean0"], ARMS["clean1"], ARMS["refill"]
        contrasts = {"T": {L: 1, C0: -0.5, C1: -0.5}, "P": {L: 1, R: -1}, "D": {R: 1, C0: -0.5, C1: -0.5},
                     "N_signed": {C0: 1, C1: -1}}
    eps, refs = load_all(runs, a.only)
    rows = []
    for ep in eps:
        t1 = time.time()
        rows += evaluate(ep, contrasts, a.n_boot, a.seed)
        print(f"[leakage] {ep.name}: done ({time.time() - t1:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    if (a.seeds or a.full_set or a.vitb or a.vs) and seed_pairs:
        allrows = df[df.subset == "all"]
        n_arm = ({"A-meanB": (1, len(arm_runs["B"]))} if a.vs else
                 {"T": (len(arm_runs["leak"]), len(arm_runs["clean"]))})
        if "refill" in arm_runs:
            n_arm.update({"P": (len(arm_runs["leak"]), len(arm_runs["refill"])),
                          "D": (len(arm_runs["refill"]), len(arm_runs["clean"]))})
        sig = {}
        for e in allrows.endpoint.unique():
            d = allrows[(allrows.endpoint == e) & allrows.contrast.isin(seed_pairs)].point.to_numpy()
            sig[e] = float(np.sqrt(np.mean(d ** 2) / 2)) if len(d) else np.nan
        df["sigma_run"] = [sig.get(e, np.nan) for e in df.endpoint]
        df["se_contrast"] = [sig.get(e, np.nan) * np.sqrt(1 / n_arm[c][0] + 1 / n_arm[c][1]) if c in n_arm else np.nan
                             for e, c in zip(df.endpoint, df.contrast)]
        df["inside_2se"] = [(abs(p) < 2 * se) if c in n_arm else None for c, p, se in zip(df.contrast, df.point, df.se_contrast)]
    elif not a.pair and not a.seeds and not a.full_set and not a.vitb and not a.vs:   # N = |clean_s0 - clean_s1|, flag contrasts below 2 N
        n = df[(df.contrast == "N_signed") & (df.subset == "all")].set_index("endpoint").point.abs()
        df["below_2N"] = [(abs(p) < 2 * n.get(e, np.nan)) if c in ("T", "P", "D") else None
                          for e, c, p in zip(df.endpoint, df.contrast, df.point)]
    mode = "vs" if a.vs else "pair" if a.pair else ("d060_full_set" if a.full_set else "d084_vitb_seeds" if a.vitb else ("d042_seeds" if a.seeds else "d031"))
    name = a.name or ("vs_" + "_".join(a.vs) if a.vs else "pair_" + "_".join(a.pair) if a.pair else {"d031": "d031_contrasts"}.get(mode, mode))
    if GROUPSET != "small" and not a.name:
        name += f"_groups_{GROUPSET}"
    write(name, df, {"mode": mode, "groups": GROUPSET, "runs": runs, "contrasts": contrasts, "n_boot": a.n_boot,
                     "seed": a.seed, "inputs": input_hashes(runs), "seconds": round(time.time() - t0),
                     "missing": []})
    print(df[df.subset.isin(["all", "DiD twin-neither"]) & ~df.contrast.str.startswith("value")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

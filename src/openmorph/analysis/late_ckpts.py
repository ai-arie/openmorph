"""D-042 sensitivity analysis (post hoc, labelled so): CHAMMI score and sub-scores averaged over the 70 / 80 / 90 / 100 %
teacher checkpoints of each arm, to damp the late-training wobble of single final checkpoints (s_leak: 35.3-36.6 over
its last 30 %). The primary analysis stays D-031 point 5 (final checkpoint only). Uses the CHAMMI files the evaluation
chains already write (features/<run>_e070 ... _e090, features/<run>); no GPU work.

Usage: python -m openmorph.analysis.late_ckpts [runs...]   -> meta/leakage/late_ckpt_chammi.md / .parquet
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
RUNS = ["s_leak", "s_leak_s1", "s_small_clean", "s_small_clean_s1", "s_small_refill", "s_small_refill_s1"]
CKPTS = ["e070", "e080", "e090", "final"]


def chammi(tag):
    p = os.path.join(ROOT, "features", tag, "CHAMMI", "scores", "knn_l2_full_results.csv")
    if not os.path.exists(p):
        return None
    c = pd.read_csv(p).set_index(["dataset", "task"])["f1_score_macro"]
    w = c["Allen", "Task_two"]
    h = (c["HPA", "Task_two"] + c["HPA", "Task_three"]) / 2
    cp = (c["CP", "Task_two"] + c["CP", "Task_three"] + c["CP", "Task_four"]) / 3
    return {"CHAMMI": 100 * (w + h + cp) / 3, "WTC": 100 * w, "HPA": 100 * h, "CP": 100 * cp}


def main(argv=None):
    runs = (argv if argv is not None else sys.argv[1:]) or RUNS
    rows = []
    for r in runs:
        for ck in CKPTS:
            v = chammi(r if ck == "final" else f"{r}_{ck}")
            if v:
                rows.append({"run": r, "ckpt": ck, **v})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no CHAMMI outputs found")
    full = df.groupby("run").filter(lambda g: len(g) == len(CKPTS))
    avg = full.groupby("run")[["CHAMMI", "WTC", "HPA", "CP"]].mean().round(2)
    avg["n_ckpts"] = full.groupby("run").size()
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=1e6, need_inodes=2, folder="meta")
    out = os.path.join(ROOT, "meta", "leakage")
    os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, "late_ckpt_chammi.parquet"), index=False)
    with open(os.path.join(out, "late_ckpt_chammi.md"), "w") as f:
        f.write("# CHAMMI over the 70-100 % checkpoints (D-042, post-hoc sensitivity analysis)\n\n")
        f.write("Mean over e070, e080, e090, final (runs with all four only):\n\n```\n" + avg.to_string() + "\n```\n\n")
        f.write("Per checkpoint:\n\n```\n" + df.round(2).to_string(index=False) + "\n```\n")
    print(avg.to_string())
    incomplete = sorted(set(df.run) - set(avg.index))
    if incomplete:
        print(f"[late_ckpts] incomplete (not averaged): {incomplete}")


if __name__ == "__main__":
    main()

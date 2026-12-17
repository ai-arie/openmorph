"""Twin / same-group / neither split of the benchmark test items against the published small subset
(D-031 point 5). Computed before any clean-arm number exists; used by the leakage analysis.

A test item has a **twin** if a key of manifests/keys_small_published.txt (what `s_leak` saw) is in
manifests/exclude_train_overlap.parquet with that item as `matched_test_id` (image-level reasons only).
Otherwise it is **same_group** if the small subset holds a training image of the item's group unit, else
**neither**. Group unit per benchmark (the finest unit above the image):

  CHAMMI-WTC  test cells (Task_one, Task_two)        twin: same field (Plate|Well|FOV)   group: same well (Plate|Well)
  CHAMMI-HPA  test cells (Task_one..three)           twin: same image (plate_well_sample) group: same antibody
  HPAv23      cells of the test antibodies           twin: same image (plate_well_sample) group: same antibody
  idr0017     all images (multi_channel_id)          twin: same field (plate|well|fov)   group: same well (plate|well)

Extra column `same_cell_line` (HPA benchmarks): the small subset has an HPA image of the item's cell line.
Twins are cross-checked against a direct identifier match of the small subset's training metadata.
UUID-named hpa0018 images (reason hpa_uuid) cannot be assigned to an item; their count is reported.
The negative-control benchmarks (JUMP-CP1, CellPHIE, RBC-MC, CHAMMI-CP) have no twins by construction.

Writes meta/twin_groups_small.parquet (benchmark, task, item, group, same_cell_line) through the guard and
prints the coverage table.

Usage: python -m openmorph.analysis.twins
"""
from __future__ import annotations

import hashlib
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from openmorph.data.overlap import hpa_ids, load_train, norm_num  # noqa: E402

B = os.path.join(ROOT, "benchmarks")
OUT = os.path.join(ROOT, "meta", "twin_groups_small.parquet")
# D-042: --against full = the same split against the FULL training set (what the released MorphEm saw)


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def grp(twin, same):
    return pd.Series(["twin" if t else ("same_group" if s else "neither") for t, s in zip(twin, same)])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--against", choices=["small", "full"], default="small")
    against = ap.parse_args().against
    global OUT
    OUT = os.path.join(ROOT, "meta", f"twin_groups_{against}.parquet")
    tr = load_train(os.path.join(ROOT, "meta", "CHAMMI-75_train_metadata.csv"))
    if against == "small":
        small = {l.strip() for l in open(os.path.join(ROOT, "manifests", "keys_small_published.txt")) if l.strip()}
    else:
        small = set(tr.key)
    ex = pq.read_table(os.path.join(ROOT, "manifests", "exclude_train_overlap.parquet")).to_pandas()
    E = ex[ex.key.isin(small)]
    print(f"[twins] small subset {len(small):,} keys; {E.key.nunique():,} of them excluded (v2b); by reason:")
    print(E.groupby("reason").key.nunique().to_string())
    ids = lambda reason: set(E.loc[E.reason == reason, "matched_test_id"].dropna())
    null = E[E.reason.isin(["allen_fov", "chammi_hpa_img_test", "hpav23_img_heldout_ab", "idr0017_field"]) & E.matched_test_id.isna()]
    print(f"[twins] image-level exclusion rows without matched_test_id: {len(null):,}")

    s = tr[tr.key.isin(small)].copy()
    assert len(s) == len(small), f"{len(small) - len(s):,} small keys not in the training metadata"
    out = []

    # ---- CHAMMI-WTC
    a = pd.read_csv(f"{B}/CHAMMI/Allen/enriched_meta.csv", usecols=["PlateId", "WellId", "FOVId", "CellId", "train_test_split"])
    a = a[a.train_test_split != "Train"]
    a["fov"] = a.PlateId.astype(str) + "|" + a.WellId.astype(str) + "|" + a.FOVId.astype(str)
    a["well"] = a.PlateId.astype(str) + "|" + a.WellId.astype(str)
    w = s[s.study == "wtc0001"]
    direct = set(w.plate + "|" + w.well + "|" + norm_num(w.fov))
    twin = a.fov.isin(ids("allen_fov"))
    assert (twin == a.fov.isin(direct)).all(), "CHAMMI-WTC: exclusion-list twins differ from the direct match"
    out.append(pd.DataFrame({"benchmark": "CHAMMI-WTC", "task": a.train_test_split.to_numpy(), "item": a.CellId.astype(str).to_numpy(),
                             "group": grp(twin, a.well.isin(set(w.plate + "|" + w.well))).to_numpy(), "same_cell_line": pd.NA}))

    # ---- HPA images of the small subset: antibodies, plate_well_sample, cell lines
    h18, h23 = hpa_ids(s)
    v = pd.read_csv(f"{B}/HPAv23/metadata.csv", usecols=["cell_id", "if_plate_id", "position", "sample", "antibody", "atlas_name"])
    v["pws"] = v.if_plate_id.astype(str) + "_" + v.position + "_" + v["sample"].astype(str)
    ab_of = v.drop_duplicates("pws").set_index("pws").antibody
    h23["antibody"] = h23.pws.map(ab_of)
    small_ab = set(h18.antibody.dropna()) | set(h23.antibody.dropna())
    norm_line = lambda x: x.astype(str).str.replace(r"[\s-]", "", regex=True).str.lower()
    small_lines = set(norm_line(pd.concat([h18.cell_line, h23.cell_line]).dropna()))
    n_uuid = int(h18.uuid_name.sum())

    # ---- CHAMMI-HPA
    c = pd.read_csv(f"{B}/CHAMMI/HPA/enriched_meta.csv", usecols=["ID", "train_test_split", "cell_type"])
    c = c[c.train_test_split != "Train"]
    c["pws"] = c.ID.str.split("_").str[1:4].str.join("_")
    c["antibody"] = "HPA" + c.ID.str.split("_").str[0].str.zfill(6)
    excl18 = set(E.key)
    direct = c.ID.isin(set(h18[h18.key.isin(excl18)].hpa_img.dropna())) | c.pws.isin(set(h23[h23.key.isin(excl18)].pws))
    twin = c.pws.isin(ids("chammi_hpa_img_test")) | c.ID.isin(set(h18[h18.key.isin(excl18) & h18.uuid_name].hpa_img))
    assert (twin == direct).all(), f"CHAMMI-HPA: exclusion-list twins differ from the direct match ({(twin != direct).sum()} items)"
    out.append(pd.DataFrame({"benchmark": "CHAMMI-HPA", "task": c.train_test_split.to_numpy(), "item": c.ID.to_numpy(),
                             "group": grp(twin, c.antibody.isin(small_ab)).to_numpy(),
                             "same_cell_line": norm_line(c.cell_type).isin(small_lines).to_numpy()}))

    # ---- HPAv23 (test antibodies)
    test_ab = set(pd.read_csv(os.path.join(ROOT, "manifests", "hpav23_test_antibodies.txt"), header=None)[0])
    t = v[v.antibody.isin(test_ab)].copy()
    t["item"] = t.pws + "_" + t.cell_id.astype("Int64").astype(str)
    direct_pws = set(h18[h18.key.isin(excl18)].pws.dropna()) | set(h23[h23.key.isin(excl18)].pws)
    twin = t.pws.isin(ids("hpav23_img_heldout_ab"))
    assert (twin == t.pws.isin(direct_pws)).all(), f"HPAv23: exclusion-list twins differ from the direct match ({(twin != t.pws.isin(direct_pws)).sum()} cells)"
    same = t.antibody.isin(small_ab | ids("hpav23_heldout_ab"))
    out.append(pd.DataFrame({"benchmark": "HPAv23", "task": "test", "item": t["item"].to_numpy(), "group": grp(twin, same).to_numpy(),
                             "same_cell_line": norm_line(t.atlas_name).isin(small_lines).to_numpy()}))

    # ---- idr0017
    b = pd.read_csv(f"{B}/idr0017/idr0017_meta.csv", usecols=["experiment.plate", "experiment.well", "microscopy.fov", "imaging.multi_channel_id"])
    b = b.drop_duplicates("imaging.multi_channel_id")
    b["field"] = b["experiment.plate"] + "|" + b["experiment.well"] + "|" + norm_num(b["microscopy.fov"])
    b["well"] = b["experiment.plate"] + "|" + b["experiment.well"]
    i = s[s.study == "idr0017"]
    twin = b.field.isin(ids("idr0017_field"))
    assert (twin == b.field.isin(set(i.plate + "|" + i.well + "|" + norm_num(i.fov)))).all(), "idr0017: twins differ from the direct match"
    out.append(pd.DataFrame({"benchmark": "idr0017", "task": "all", "item": b["imaging.multi_channel_id"].to_numpy(),
                             "group": grp(twin, b.well.isin(set(i.plate + "|" + i.well))).to_numpy(), "same_cell_line": pd.NA}))

    df = pd.concat(out, ignore_index=True)
    df["same_cell_line"] = df.same_cell_line.astype("boolean")
    tab = df.groupby(["benchmark", "task", "group"]).size().unstack("group", fill_value=0)
    tab = tab.reindex(columns=["twin", "same_group", "neither"], fill_value=0)
    tab["total"] = tab.sum(1)
    for g in ["twin", "same_group", "neither"]:
        tab[f"{g} %"] = (100 * tab[g] / tab.total).round(1)
    print(f"\n[twins] coverage against the {against} training set:")
    print(tab.to_string())
    print(f"\n[twins] {against}-set hpa0018 files with UUID names (cannot be assigned to an item): {n_uuid:,}; "
          f"excluded as hpa_uuid: {E[E.reason == 'hpa_uuid'].key.nunique():,}")

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).ensure(need_bytes=len(df) * 80 + 1e6, need_inodes=1, folder="meta")
    df.to_parquet(OUT + ".partial", index=False, compression="zstd")
    os.replace(OUT + ".partial", OUT)
    print(f"[twins] wrote {os.path.relpath(OUT, ROOT)}: {len(df):,} items; exclusion list sha16 "
          f"{sha16(os.path.join(ROOT, 'manifests', 'exclude_train_overlap.parquet'))}, reference keys: {against} set; small keys sha16 "
          f"{sha16(os.path.join(ROOT, 'manifests', 'keys_small_published.txt'))}")


if __name__ == "__main__":
    main()

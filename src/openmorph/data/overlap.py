"""Train/benchmark overlap (D5, docs/03_DATA.md §4): candidate exclusions and benchmark twins.

Matches the FULL training metadata (what MorphEm saw) against every benchmark, by
identifiers at each benchmark's own unit, plus exact file copies by S3 ETag (= MD5 of the
file for single-part uploads). Every match is tagged with the rule that produced it, so the
owner can choose the rules before the exclusion list is fixed (the project log).

Outputs (one Parquet each, written through the storage guard)
  candidates  key, study, image, rule, benchmark, matched_id    (training side, one row per key x rule)
  twins       benchmark, split, item, rule                     (benchmark side: items with a twin)

Rules (unit in brackets)
  allen_fov       CHAMMI-WTC cell's field (PlateId|WellId|FOVId) == wtc0001 image field
  allen_plate     same PlateId                                                 (stricter option)
  chammi_hpa_img  CHAMMI-HPA ID (antibody_plate_well_sample) == hpa0018 image, or plate_well_sample == hpa0023 image
  hpav23_img      HPAv23 image (if_plate_id_position_sample) == hpa0023 image or hpa0018 plate_well_sample
  hpa_uuid        hpa0018 images named by UUID: cannot be matched by name     (conservative option)
  hpav23_test_ab  training HPA image whose antibody is an HPAv23 TEST antibody (stricter option)
  chammi_hpa_line training HPA image of CHAMMI-HPA's held-out cell line (Task_two: HEK 293) (stricter option)
  idr0017_field   same plate + well + field                                    (= same image)
  idr0017_plate   same plate                                                   (stricter option)
  jump_plate      same plate (JUMP-CP1 evaluation plates)
  plate_any       any benchmark plate id (CHAMMI-CP, JUMP) found in any training study
  md5             exact file copy (ETag equal, single-part uploads only)

Usage
    python -m openmorph.data.overlap --out-candidates manifests/overlap_candidates.parquet \
        --out-twins manifests/benchmark_twins.parquet
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

TRAIN_PREFIX = "CHAMMI-75/CHAMMI-75_train/"
AFFECTED = ["hpa0018", "hpa0023", "idr0017", "jump0001", "wtc0001"]


def norm_num(s: pd.Series) -> pd.Series:
    """'11933.0' -> '11933'; leaves non-numeric strings alone."""
    return s.astype(str).str.replace(r"\.0$", "", regex=True)


def load_train(path):
    cols = ["experiment.study", "experiment.plate", "experiment.well", "microscopy.fov",
            "imaging.multi_channel_id", "biology.cell_line", "storage.path"]
    t = pcsv.read_csv(path, convert_options=pcsv.ConvertOptions(
        include_columns=cols, column_types={c: pa.string() for c in cols}))
    df = t.to_pandas()
    df["key"] = TRAIN_PREFIX + df["storage.path"].str.partition("/")[2]
    return df.rename(columns={"experiment.study": "study", "experiment.plate": "plate",
                              "experiment.well": "well", "microscopy.fov": "fov",
                              "imaging.multi_channel_id": "image", "biology.cell_line": "cell_line"})


def hpa_ids(tr):
    """Image ids for hpa0018 / hpa0023 training rows: antibody (if known) and plate_well_sample."""
    h18 = tr[tr.study == "hpa0018"].copy()
    name = h18["key"].str.extract(r"hpa0018/(.+)-ch\d\.png$")[0]
    parts = name.str.split("_")
    named = name.str.match(r"^\d+_\d+_[A-Z]\d+_\d+")
    # antibody_plate_well_sample, or the whole name for UUID-named images (CHAMMI-HPA uses both)
    h18["hpa_img"] = parts.str[:4].str.join("_").where(named, name)
    h18["pws"] = parts.str[1:4].str.join("_").where(named)              # plate_well_sample
    h18["antibody"] = ("HPA" + parts.str[0].str.zfill(6)).where(named)
    h18["uuid_name"] = ~named
    h23 = tr[tr.study == "hpa0023"].copy()
    m = h23["key"].str.extract(r"hpa0023/\d+/(\d+)_([A-Z]\d+)_(\d+)_(\d+)_cell_image")
    h23["pws"] = m[0] + "_" + m[1] + "_" + m[2]
    h23["hpa_img"] = None
    h23["antibody"] = None
    h23["uuid_name"] = False
    return h18, h23


def rows(df, rule, bench, matched):
    val = lambda x: x.to_numpy() if isinstance(x, pd.Series) else x  # never align on the index
    return pd.DataFrame({"key": df["key"].to_numpy(), "study": df["study"].to_numpy(), "image": df["image"].to_numpy(),
                         "rule": rule, "benchmark": val(bench), "matched_id": val(matched)})


def build(train_meta, bench_dir, inventory_etag=None, test_antibodies=None, log=print):
    tr = load_train(train_meta)
    log(f"training metadata: {len(tr):,} files, {tr.study.nunique()} studies")
    cand, twins = [], []

    # ---------------- CHAMMI-WTC (Allen) vs wtc0001
    a = pd.read_csv(f"{bench_dir}/CHAMMI/Allen/enriched_meta.csv",
                    usecols=["PlateId", "WellId", "FOVId", "CellId", "train_test_split"])
    a["fovkey"] = a.PlateId.astype(str) + "|" + a.WellId.astype(str) + "|" + a.FOVId.astype(str)
    w = tr[tr.study == "wtc0001"].copy()
    w["fovkey"] = w.plate + "|" + w.well + "|" + norm_num(w.fov)
    hit = w[w.fovkey.isin(set(a.fovkey))]
    cand.append(rows(hit, "allen_fov", "CHAMMI-WTC", hit.fovkey))
    hit = w[w.plate.isin(set(a.PlateId.astype(str)))]
    cand.append(rows(hit, "allen_plate", "CHAMMI-WTC", hit.plate))
    t = a[a.fovkey.isin(set(w.fovkey))]
    twins.append(pd.DataFrame({"benchmark": "CHAMMI-WTC", "split": t.train_test_split.to_numpy(), "item": t.CellId.astype(str).to_numpy(), "rule": "allen_fov"}))
    log(f"CHAMMI-WTC: {a.fovkey.isin(set(w.fovkey)).mean():.1%} of {len(a):,} cells have a wtc0001 field twin")

    # ---------------- HPA: CHAMMI-HPA and HPAv23 vs hpa0018 / hpa0023
    h18, h23 = hpa_ids(tr)
    hpa = pd.concat([h18, h23])
    c = pd.read_csv(f"{bench_dir}/CHAMMI/HPA/enriched_meta.csv", usecols=["ID", "train_test_split", "cell_type"])
    c["pws"] = c.ID.str.split("_").str[1:4].str.join("_")
    v = pd.read_csv(f"{bench_dir}/HPAv23/metadata.csv", usecols=["cell_id", "if_plate_id", "position", "sample", "antibody"])
    v["pws"] = v.if_plate_id.astype(str) + "_" + v.position + "_" + v["sample"].astype(str)
    v["item"] = v.pws + "_" + v.cell_id.astype("Int64").astype(str)

    hit = hpa[hpa.hpa_img.isin(set(c.ID)) | (hpa.study.eq("hpa0023") & hpa.pws.isin(set(c.pws)))]
    cand.append(rows(hit, "chammi_hpa_img", "CHAMMI-HPA", hit.pws))
    seen_pws = set(hpa.pws.dropna())
    t = c[c.ID.isin(set(h18.hpa_img.dropna())) | c.pws.isin(set(h23.pws))]
    twins.append(pd.DataFrame({"benchmark": "CHAMMI-HPA", "split": t.train_test_split.to_numpy(), "item": t.ID.to_numpy(), "rule": "chammi_hpa_img"}))
    log(f"CHAMMI-HPA: {len(t) / len(c):.1%} of {len(c):,} cells have a training image twin")

    hit = hpa[hpa.pws.isin(set(v.pws))]
    cand.append(rows(hit, "hpav23_img", "HPAv23", hit.pws))
    t = v[v.pws.isin(seen_pws)]
    twins.append(pd.DataFrame({"benchmark": "HPAv23", "split": "all", "item": t["item"].to_numpy(), "rule": "hpav23_img"}))
    log(f"HPAv23: {len(t) / len(v):.1%} of {len(v):,} cells are on an image that is in training")

    hit = h18[h18.uuid_name & ~h18.hpa_img.isin(set(c.ID))]  # UUID names not already matched to CHAMMI-HPA
    cand.append(rows(hit, "hpa_uuid", "HPAv23", "uuid-name-not-matchable"))
    # antibody of hpa0023 images comes from HPAv23 (all of them are HPAv23 images)
    ab_of = v.drop_duplicates("pws").set_index("pws").antibody
    hpa["antibody"] = hpa.antibody.fillna(hpa.pws.map(ab_of))
    if test_antibodies:
        test_ab = set(pd.read_csv(test_antibodies, header=None)[0])
        hit = hpa[hpa.antibody.isin(test_ab)]
        cand.append(rows(hit, "hpav23_test_ab", "HPAv23", hit.antibody))
    hit = hpa[hpa.cell_line.str.replace(" ", "").str.lower().eq("hek293")]
    cand.append(rows(hit, "chammi_hpa_line", "CHAMMI-HPA", hit.cell_line))

    # ---------------- idr0017
    b = pd.read_csv(f"{bench_dir}/idr0017/idr0017_meta.csv",
                    usecols=["experiment.plate", "experiment.well", "microscopy.fov", "imaging.multi_channel_id"])
    b["field"] = b["experiment.plate"] + "|" + b["experiment.well"] + "|" + norm_num(b["microscopy.fov"])
    i = tr[tr.study == "idr0017"].copy()
    i["field"] = i.plate + "|" + i.well + "|" + norm_num(i.fov)
    hit = i[i.field.isin(set(b.field))]
    cand.append(rows(hit, "idr0017_field", "idr0017", hit.field))
    hit = i[i.plate.isin(set(b["experiment.plate"]))]
    cand.append(rows(hit, "idr0017_plate", "idr0017", hit.plate))
    t = b[b.field.isin(set(i.field))].drop_duplicates("imaging.multi_channel_id")
    twins.append(pd.DataFrame({"benchmark": "idr0017", "split": "all", "item": t["imaging.multi_channel_id"].to_numpy(), "rule": "idr0017_field"}))
    log(f"idr0017: {len(t) / b['imaging.multi_channel_id'].nunique():.1%} of {b['imaging.multi_channel_id'].nunique():,} images have a same-field twin")

    # ---------------- plates of JUMP-CP1 and CHAMMI-CP in ANY training study
    jp = {os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{bench_dir}/Jump-CP/*/sc-metadata.csv")}
    cp = pd.read_csv(f"{bench_dir}/CHAMMI/CP/enriched_meta.csv", usecols=["Plate", "Key", "train_test_split"], dtype={"Plate": str})
    bench_plates = {p: "JUMP-CP1" for p in jp} | {str(p): "CHAMMI-CP" for p in cp.Plate.unique()}
    hit = tr[tr.plate.isin(bench_plates)]
    cand.append(rows(hit, "plate_any", hit.plate.map(bench_plates), hit.plate))
    log(f"JUMP-CP1 / CHAMMI-CP plates found in training: {hit.plate.nunique()} "
        f"(of {len(jp)} JUMP and {cp.Plate.nunique()} CHAMMI-CP plates)")

    # ---------------- exact file copies by ETag
    if inventory_etag:
        inv = pq.read_table(inventory_etag, columns=["key", "size", "etag"]).to_pandas()
        inv = inv[~inv.etag.str.contains("-")]  # multipart ETags are not MD5s
        is_tr = inv.key.str.startswith(TRAIN_PREFIX)
        test = inv[~is_tr]
        trn = inv[is_tr]
        dup = trn.merge(test, on=["etag", "size"], suffixes=("", "_bench"))
        dup["study"] = dup.key.str.split("/").str[2]
        dup["benchmark"] = dup.key_bench.str.split("/").str[2]
        img_of = tr.set_index("key").image
        cand.append(pd.DataFrame({"key": dup.key.to_numpy(), "study": dup.study.to_numpy(),
                                  "image": dup.key.map(img_of).to_numpy(), "rule": "md5",
                                  "benchmark": dup.benchmark.to_numpy(), "matched_id": dup.key_bench.to_numpy()}))
        twins.append(pd.DataFrame({"benchmark": dup.benchmark.to_numpy(), "split": "file",
                                   "item": dup.key_bench.to_numpy(), "rule": "md5"}))
        log(f"exact file copies (ETag): {dup.key.nunique():,} training files = {dup.key_bench.nunique():,} benchmark files; "
            f"by study {dup.study.value_counts().to_dict()}")

    cand = pd.concat(cand, ignore_index=True)
    twins = pd.concat(twins, ignore_index=True)
    return tr, cand, twins


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-meta", default="meta/CHAMMI-75_train_metadata.csv")
    p.add_argument("--bench-dir", default="benchmarks")
    p.add_argument("--inventory-etag", default="meta/s3_inventory_etag.parquet")
    p.add_argument("--hpav23-test-antibodies", default="manifests/hpav23_test_antibodies.txt",
                   help="copy of benchmarks/HPAv23/annotations/test_antibodies.txt from the CHAMMI-75 repo")
    p.add_argument("--out-candidates", required=True)
    p.add_argument("--out-twins", required=True)
    p.add_argument("--config", default="configs/storage.toml")
    a = p.parse_args(argv)
    sys.path.insert(0, "tools")
    from storage_guard import Guard
    guard = Guard.from_config(a.config)
    _, cand, twins = build(a.train_meta, a.bench_dir,
                           a.inventory_etag if os.path.exists(a.inventory_etag) else None,
                           a.hpav23_test_antibodies)
    for df, out in [(cand, a.out_candidates), (twins, a.out_twins)]:
        rel = os.path.relpath(os.path.abspath(out), guard.root)
        if not rel.startswith(".."):  # inside the project: guarded write
            guard.ensure(need_bytes=len(df) * 200 + 1e7, need_inodes=1, folder=rel.split(os.sep)[0])
        df.to_parquet(out + ".partial", index=False, compression="zstd")
        os.replace(out + ".partial", out)
        print(f"wrote {out}: {len(df):,} rows")


if __name__ == "__main__":
    sys.exit(main())

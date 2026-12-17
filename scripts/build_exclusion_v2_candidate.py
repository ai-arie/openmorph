import sys, hashlib, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "tools")
from storage_guard import Guard
R = "../venvs/refs/CHAMMI-75/benchmarks/HPAv23/annotations/"
ab = {s: set(pd.read_csv(R + f"{s}_antibodies.txt", header=None)[0]) for s in ("train", "valid", "test")}
heldout_ab = ab["valid"] | ab["test"]
c = pq.read_table("meta/overlap_candidates_draft.parquet").to_pandas()
print("draft rules:", c.groupby("rule").key.nunique().to_dict())
v1 = pq.read_table("manifests/exclude_train_overlap.parquet").to_pandas()
v1keys = set(v1.key)
# HPAv23 image -> antibody split
v = pd.read_csv("benchmarks/HPAv23/metadata.csv", usecols=["if_plate_id", "position", "sample", "antibody"]).drop_duplicates()
v["pws"] = v.if_plate_id.astype(str) + "_" + v.position.astype(str) + "_" + v["sample"].astype(str)
held_pws = set(v[v.antibody.isin(heldout_ab)].pws)
# CHAMMI-HPA images with any non-Train cell
hp = pd.read_csv("benchmarks/CHAMMI/HPA/enriched_meta.csv", usecols=["ID", "train_test_split"])
hp["pws"] = hp.ID.str.split("_").str[1:].str.join("_")
t = hp[hp.train_test_split != "Train"]
test_id, test_pws = set(t.ID), set(t.pws)
name = c.key.str.rsplit("/", n=1).str[1]
c["img_name"] = name.str.replace(r"-ch\d+\.png$", "", regex=True)
c["pws_k"] = c.img_name.str.split("_").str[1:4].str.join("_")
parts = []
def add(mask, reason): 
    d = c[mask][["key", "study", "image", "benchmark", "matched_id"]].copy(); d["reason"] = reason; parts.append(d)
add(c.rule.isin(["allen_fov", "idr0017_field", "hpa_uuid"]), None)
parts[-1]["reason"] = c.loc[parts[-1].index, "rule"]
add((c.rule == "hpav23_img") & (c.matched_id.isin(held_pws)), "hpav23_img_heldout_ab")
m18 = (c.rule == "chammi_hpa_img") & (c.study == "hpa0018") & (c.img_name.isin(test_id))
m23 = (c.rule == "chammi_hpa_img") & (c.study == "hpa0023") & (c.matched_id.isin(test_pws) | c.pws_k.isin(test_pws))
add(m18 | m23, "chammi_hpa_img_test")
img_level = pd.concat(parts)
# D-008 extras: split unit = antibody (HPAv23 valid/test) and cell line (CHAMMI-HPA Task_two: HEK 293)
inv = pq.read_table("meta/s3_inventory.parquet").to_pandas()
h18 = inv[inv.key.str.contains("CHAMMI-75_train/hpa0018/")].copy()
nm = h18.key.str.rsplit("/", n=1).str[1].str.replace(r"-ch\d+\.png$", "", regex=True)
p0 = nm.str.split("_").str[0]
named = p0.str.fullmatch(r"\d+")
h18["antibody"] = ("HPA" + p0.str.zfill(6)).where(named)
e1 = h18[h18.antibody.isin(heldout_ab)][["key"]].assign(study="hpa0018", image=None, benchmark="HPAv23", matched_id=h18.antibody, reason="hpav23_heldout_ab")
e2 = c[c.rule == "chammi_hpa_line"][["key", "study", "image", "benchmark", "matched_id"]].assign(reason="chammi_hpa_line")
full = pd.concat([img_level, e1, e2])
size = inv.set_index("key")["size"]
def rep(name, keys):
    k = pd.Series(sorted(keys)); st = k.str.split("/").str[2]
    g = pd.DataFrame({"study": st, "GB": k.map(size).to_numpy() / 1e9}).groupby("study").agg(keys=("GB", "size"), GB=("GB", "sum")).round(1)
    print(f"\n{name}: {len(k):,} keys"); print(g.to_string())
A, B = set(img_level.key), set(full.key)
rep("v1 (R1, active)", v1keys); rep("v2a image-level test-side", A); rep("v2b = v2a + held-out antibodies + HEK 293 (D-008 units)", B)
rep("released by v2b (in v1, not in v2b) = to download", v1keys - B)
rep("released by v2a", v1keys - A)
new = B - v1keys
rep("new in v2b (not in v1)", new)
ext3 = set(pd.read_csv("manifests/pretrain_keys_full_ext3.txt", sep="\t", header=None, usecols=[0])[0])
small = set(pd.read_csv("manifests/pretrain_keys_small_part1.txt", sep="\t", header=None, usecols=[0])[0])
print("\nnew-in-v2b keys already packed: ext3", len(new & ext3), "small_part1", len(new & small))
print("hpa0018 packed in ext3:", sum("/hpa0018/" in k for k in ext3), "of which excluded by v2b:", len({k for k in ext3 if "/hpa0018/" in k} & B))
out = full.rename(columns={"benchmark": "matched_benchmark", "matched_id": "matched_test_id"})[["key", "study", "image", "reason", "matched_benchmark", "matched_test_id"]].astype("string")
Guard.from_config("configs/storage.toml").ensure(need_bytes=4e7, need_inodes=1, folder="manifests") if hasattr(Guard, "ensure") else None
p = "manifests/exclude_train_overlap_v2_candidate.parquet"
pq.write_table(pa.Table.from_pandas(out, preserve_index=False), p, compression="zstd")
print("\nwrote", p, len(out), "rows", out.key.nunique(), "keys sha16", hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])

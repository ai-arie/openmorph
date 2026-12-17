# Data cleaning

All matching runs against the **full** CHAMMI-75 training metadata (8,029,583 files, 74 studies), i.e. what MorphEm
was trained on. Code: `src/openmorph/data/overlap.py` (identifiers), `src/openmorph/data/content.py` (file
contents), `scripts/build_exclusion_v2_candidate.py` and `scripts/activate_exclusion_v2b.py` (the final list),
`src/openmorph/data/plan.py` (applies the lists), `tests/test_overlap.py` (checks them).

## 1. Train/benchmark overlap

| Benchmark | Training study | Benchmark items with the same image in training | Matched by |
|---|---|---|---|
| CHAMMI-WTC | `wtc0001` | 100 % of 65,103 cells (5,471 fields) | plate + well + field of view |
| CHAMMI-HPA | `hpa0018` (+ `hpa0023`) | 100 % of 66,936 cells | image id |
| HPAv23 | `hpa0023`, `hpa0018` | 97.6 % of 1,138,378 cells | plate + well + sample |
| IDR0017 | `idr0017` | 44.1 % of 122,880 images | plate + well + field (pixel-checked: the benchmark image is an exact crop of the training image) |
| JUMP-CP1, CHAMMI-CP, CellPHIE, RBC-MC | – | 0 | plate ids, file hashes |

No benchmark file is byte-identical to a training file, so a file-hash check alone finds nothing.

**Rule used (test side):** a training image is excluded if it is the same image as a benchmark **test or
validation** item. Images that match only a benchmark's *training* split stay, because the benchmark classifier is
trained on them anyway. For the split units we exclude whole groups:
- all images of the HPAv23 held-out (validation and test) antibodies;
- all HEK 293 images (CHAMMI-HPA's held-out cell line);
- `hpa0018` images named only by a UUID, which cannot be matched by name. Within-benchmark duplicates show that they
  are the same images as named ones.

Result: `exclude_train_overlap.parquet`, **627,016 files**, one row per file and matching rule (736,504 rows), with the
matched benchmark item.

| Rule | Files matched (a file can match several rules) |
|---|---:|
| `chammi_hpa_img_test` (CHAMMI-HPA test images) | 148,216 |
| `allen_fov` (CHAMMI-WTC fields) | 131,304 |
| `idr0017_field` | 108,416 |
| `hpa_uuid` | 106,640 |
| `hpav23_img_heldout_ab` | 99,092 |
| `hpav23_heldout_ab` | 86,416 |
| `chammi_hpa_line` (HEK 293) | 56,420 |

(Counts are files, i.e. single channel images.)

## 2. Exact duplicates

Files whose content (MD5) occurs more than once in the training set; one copy is kept.
`exclude_train_duplicates.parquet`, 89,213 files (largest: `nidr0007`, every image stored twice; `wtc0001`;
`idr0011`).

## 3. Content copies of excluded files

355 `hpa0018` / `hpa0023` files have the same content as an excluded file under a different name. `plan.py` drops
them (`exclude_train_content_copies.txt` in the results dataset).

## 4. Result

8,029,583 − 627,016 (overlap) − 89,213 (duplicates) − 355 (copies) = 8,029,583 − 716,584 = **7,312,999 files, 74 studies** (`pretrain_keys_s_clean.txt`, SHA-256 prefix
`a9920fb73f83d305`). Both released models are trained on this list.

## 5. Loader fixes (not data removal)

- The first entry of every centroid list in the guidance files is a background point; it is skipped.
- Files without centroids (6.1 % of the clean set) get a random crop of the study's crop size; MorphEm uses the whole
  image.

## 6. The overlap arms

To measure the overlap's effect, the small subset (1,679,765 files) is trained three ways with the same recipe:
- `s_leak`: as published;
- `s_small_clean`: overlap removed, duplicates kept, so the arms differ in the overlap only;
- `s_small_refill`: each removed image replaced by a non-overlapping image of the same study.

At ViT-S the three score the same within seed noise (see the README).

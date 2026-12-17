# OpenMorph

DINO ViT-S and ViT-B models trained on [CHAMMI-75](https://github.com/CaicedoLab/CHAMMI-75) (arXiv 2512.20833) with
the benchmark test images removed from the training data, and the code to build that data, train, evaluate, and measure
how much train/benchmark overlap changes the scores. Architecture, recipe and file layout follow
[MorphEm](https://huggingface.co/CaicedoLab/MorphEm), the model released with CHAMMI-75.

**Models:** [openmorph-vit-s-clean](https://huggingface.co/ai-arie/openmorph-vit-s-clean) and
[openmorph-vit-b-clean](https://huggingface.co/ai-arie/openmorph-vit-b-clean), in the Hugging Face collection
[OpenMorph](https://huggingface.co/collections/ai-arie/openmorph-6b1e9e16d7e04aa1162218c6). Key lists, exclusion lists
and all scores are in the dataset
[openmorph-chammi75-clean-results](https://huggingface.co/datasets/ai-arie/openmorph-chammi75-clean-results).

## Findings

### 1. Clean training data

The published training set (8,029,583 files, 74 studies) shares images with the test sets of three of the six
CHAMMI-75 benchmarks (CHAMMI, HPAv23, IDR0017). We removed those images, exact duplicates and copies: 716,584 files,
leaving 7,312,999. The key list and both exclusion lists are published; `tests/test_overlap.py` checks that no
excluded key enters a clean key list. Details: [docs/DATA_CLEANING.md](docs/DATA_CLEANING.md).

### 2. Scores of the clean models

All six CHAMMI-75 benchmarks, run with the benchmark scripts of the CHAMMI-75 repository, with two corrections:

- **HPAv23, all unique categories (uq):** the repository's `evaluate.py` passes a label-set name that the scoring script
  does not recognise, so it scores the 19 challenge categories (ch) a second time. We pass the name that selects all 31
  categories. This applies to every model in the table, including MorphEm.
- **IDR0017, ViT-B only:** the whitening step is computed in float64. In float32, as in the script, it gives invalid
  values (NaN) for the larger ViT-B features. The ViT-S models and MorphEm use float32 as published; for MorphEm,
  float64 changes the AUROC by 0.01 points.

The same pipeline reproduces MorphEm's published scores (CHAMMI 48.76).

| Model | CHAMMI | WTC | HPA | CP | HPAv23 (uq / ch) | IDR0017 | JUMP-CP1 | CellPHIE | RBC-MC |
|---|---|---|---|---|---|---|---|---|---|
| MorphEm ViT-S (released) | 48.76 | 61.72 | 55.84 | 28.72 | 44.03 / 59.16 | 75.47 | 76.32 | 80.51 | 66.71 |
| OpenMorph ViT-S, clean | 38.53 | 45.18 | 42.31 | 28.09 | 41.46 / 56.09 | 75.81 | 78.51 | 79.33 | 66.86 |
| OpenMorph ViT-S, 3 seeds | 37.56 | 41.75 | 42.31 | 28.61 | 41.45 / 56.12 | 75.52 | 77.82 | 79.41 | 65.58 |
| OpenMorph ViT-B, clean | 43.31 | 46.89 | 53.96 | 29.09 | 43.34 / 58.63 | 75.77 | 77.23 | 80.26 | 67.91 |

- **ViT-S** (same size as MorphEm): on par with MorphEm on IDR0017, JUMP-CP1, CellPHIE and RBC-MC (MorphEm's scores lie
  inside the 95 % intervals of the clean ViT-S, see its model card), about 3 AP lower on HPAv23, about 10 points lower on CHAMMI (WTC and HPA subsets).
- **ViT-B** (about four times the compute per image of MorphEm's ViT-S): within about one point of MorphEm on HPAv23,
  IDR0017, JUMP-CP1, CellPHIE and RBC-MC (+1.2 there, but runs that differ only in the seed vary by about 0.9), 5.5
  points lower on CHAMMI, almost all of it on the WTC subset (−14.8).

**Which model to use:** for the best scores on CHAMMI-like tasks, MorphEm. The OpenMorph models when you evaluate on
the CHAMMI-75 benchmarks and need a model that has not seen their test images, or as a clean baseline; the ViT-B is
the stronger of the two.

### 3. How much the overlap changes the scores

Matched runs on the small subset (two seeds per arm), with the overlap kept as published, removed, or (ViT-S) replaced
by other images of the same studies.

| Small subset, ViT-S | CHAMMI (seed 0 / seed 1) | WTC |
|---|---|---|
| as published (overlap kept) | 35.33 / 36.43 | 39.23 / 39.15 |
| overlap removed | 37.14 / 36.54 | 40.84 / 38.57 |
| overlap replaced by other images of the same studies | 35.61 / 37.48 | 38.22 / 39.25 |

| Small subset, ViT-B | CHAMMI (seed 0 / seed 1) | WTC |
|---|---|---|
| as published (overlap kept) | 39.62 / 37.08 | 49.34 / 44.80 |
| overlap removed | 35.97 / 40.73 | 42.41 / 42.16 |

- **ViT-S, small subset:** no effect beyond seed noise on any benchmark.
- **ViT-S, full set:** one ViT-S trained on the full set as published, with the overlap and the duplicates, as MorphEm
  was, scores CHAMMI 39.17, against 37.56 for the mean of the three clean seeds. WTC is not higher (40.58 against
  41.75), but HPA is 5.4 points higher (47.71 against 42.31; clean seeds 41.19 to 43.44). With a single run with the
  overlap this is a possible effect, not an established one (t-test over runs: p = 0.054, 95 % CI −0.2 to +11.0;
  resampling the test images alone gives 4.6 to 6.3).
- **ViT-B:** CHAMMI-WTC is 4.8 points higher with the overlap. Both overlap runs score above both clean runs, also at
  every checkpoint from 10 % of training on, but with two runs per arm the difference is not statistically significant
  (t-test over runs: p = 0.17, 95 % CI −5 to +15; resampling the test images alone gives 2.9 to 6.6). The CHAMMI score
  over all three subsets is the same in both arms (38.35). CHAMMI-HPA, CHAMMI-CP, HPAv23, IDR0017, JUMP-CP1, CellPHIE and RBC-MC did not change beyond
  seed noise (HPAv23 macro AP −0.2 [−0.8, 0.2] on all categories, +0.2 [0.0, 0.5] on the challenge categories).

We therefore found no established effect of the overlap. Two differences are suggestive: CHAMMI-HPA for the ViT-S on the
full set, and CHAMMI-WTC for the ViT-B on the small subset. Even at face value, neither is large enough to
explain MorphEm's lead on WTC (15 to 20 points).
Seed noise is large on CHAMMI-HPA (13 points between the two clean small-subset ViT-B seeds), so single-seed CHAMMI comparisons need care.

### What we checked about the CHAMMI gap

We could not reproduce MorphEm's CHAMMI-WTC and CHAMMI-HPA scores. What we ruled out:

- **The overlap and the duplicates:** the full set as published, with our pipeline, gives CHAMMI 39.17 (above). They may
  account for part of the HPA gap (+5.4 of 13.5 points, one run), but not for the WTC gap.
- **Our data loader and trainer:** we started from MorphEm's released weights at 70 % of the schedule and continued
  training with the authors' own code (`src/openmorph/ref_ws.py`). On the public data, WTC falls from 61.7 to 53.2
  within about 2 % of the schedule, as it does with our loader (54.1).
- **Loader details:** float16 instead of uint8 views (+0.8 WTC), one instead of four samples per decoded image
  (−0.3), adding the CHAMMI training-split crops to the training data (+1.4 WTC at 30 % of training).
- **Precision:** bf16 vs. TF32: under one point (compared at 10 % of training).
- **Evaluation:** our pipeline gives MorphEm's published scores.

The difference most likely comes from a detail of the original training data or setup that the public release does
not contain. We may be missing something. The CHAMMI-75 authors were informed and were helpful throughout.

## What is where

| Path | Content |
|---|---|
| `src/openmorph/data/` | metadata, overlap matching (`overlap.py`, `content.py`), duplicate and key selection (`select.py`, `refill.py`), training plans (`plan.py`), the sharded DINO data loader (`dataset.py`, guided crops; crop sizes copied from MorphEm) |
| `src/openmorph/models/vit.py` | ViT + DINO head, parameter names identical to MorphEm |
| `src/openmorph/train.py` | DDP training, bf16, checkpoints |
| `src/openmorph/eval/` | runs the CHAMMI-75 benchmark scripts (two corrections, see [above](#2-scores-of-the-clean-models)), reading benchmark files from tar shards (`step.py`, `shardfs.py`); model wrappers (`models.py`) |
| `src/openmorph/analysis/` | twin groups and the paired-bootstrap leakage contrasts (`twins.py`, `leakage.py`), IDR0017 image-group subsets |
| `src/openmorph/ref_ws.py` | warm start from MorphEm's weights with the authors' own loader and trainer |
| `tools/` | bucket inventory, packing to ~1 GB tar shards, guidance-to-Parquet, CellPHIE conversion, storage guard, GPU metering |
| `scripts/` | exclusion-list builders, key lists of the overlap arms, benchmark packing, evaluation chain |
| `configs/` | recipe (`recipe_morphem.yaml`) and one file per reported run (`runs/`) |
| `tests/test_overlap.py` | asserts that no excluded key enters any clean key list or shard |
| `docs/` | [data cleaning](docs/DATA_CLEANING.md), [how to reproduce](docs/REPRODUCE.md) |

Comments in the code cite decision numbers (`D-0xx`) of the project log, which is not part of this repository.

## Runs

| Run | Data | Model | Role |
|---|---|---|---|
| `s_clean` (+ `_s1`, `_s3`; `_s2` collapsed at epoch 37 and is reported, not used) | full set − overlap − duplicates (7.31 M files) | ViT-S | **released** |
| `b_clean` | same | ViT-B | **released** |
| `s_small_clean`, `s_small_refill`, `s_leak` (2 seeds each) | small subset: overlap removed / replaced / kept | ViT-S | overlap effect |
| `b_small_clean`, `b_small_leak` (2 seeds each) | small subset: overlap removed / kept | ViT-B | overlap effect |
| `s_full_leak` | full set as published | ViT-S | MorphEm's data with our pipeline |
| `s_full_leak_ws_*`, `s_small_abl30_*` | warm starts, 30 % ablations | ViT-S | pipeline checks |

Runs with the overlap are for measurement only; their weights are not released.

## License

Code: MIT (see `LICENSE`). Parts are adapted from the CHAMMI-75 repository (MIT) and from DINO (Apache-2.0); see
`NOTICE`. Model weights: MIT, as MorphEm. The training images keep their own licenses; see the model cards.

## Acknowledgements

Compute resources were provided by the hessian.AI Innovation Lab, funded by the Hessian Ministry for Digital
Strategy and Innovation (grant no. S-DIW04/0013/003).

## Citation

If you use this code or the models, please cite CHAMMI-75 first:

```bibtex
@inproceedings{agrawal2026chammi,
  title     = {{CHAMMI}-75: Pre-training multi-channel models with heterogeneous microscopy images},
  author    = {Vidit Agrawal and John Peters and Tyler N. Thompson and Mohammad Vali Sanian and Chau Pham and
               Nikita Moshkov and Arshad Kazi and Aditya Pillai and Jack Freeman and Byunguk Kang and
               Samouil L. Farhi and Ernest Fraenkel and Ron M. Stewart and Lassi Paavolainen and
               Bryan A. Plummer and Juan C. Caicedo},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=SLjqdj3LPk}
}
```

```bibtex
@misc{openmorph2026,
  title        = {{OpenMorph}: {DINO} {ViT-S} and {ViT-B} retrained on {CHAMMI}-75 without train/benchmark overlap},
  author       = {Dadashev, Lev},
  year         = {2026},
  howpublished = {\url{https://github.com/ai-arie/openmorph}}
}
```

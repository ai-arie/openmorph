# Project rules

Comments in the code refer to these rules ("project rule N") and to decision numbers (`D-0xx`) of the project log,
which is not part of this repository.

1. **Storage guard before every write.** Data files, shards, checkpoints and features are written only after
   `tools/storage_guard.py` confirms the budgets in `configs/storage.toml`.
2. **Few files.** No archive is extracted and no file is written per image, channel or cell. Images live in ~1 GB tar
   shards, tables in Parquet, logs in append-only files; the training loader streams from the tar files.
3. **Every GPU job is metered** (`tools/gpu_run.sh`), so GPU hours can be reported per run.
4. **No train/benchmark overlap.** No key in `manifests/exclude_train_overlap.parquet` may enter a pretraining key list,
   except for the runs that measure the overlap (named `*leak*`). `tests/test_overlap.py` must pass before every
   pretraining job. Runs with the overlap are never released.
5. **Licenses.** A study without a row in `manifests/licenses.csv` is excluded.
6. **Frozen evaluation.** The benchmark protocols and the benchmark list were fixed before the first result. The
   benchmark scripts are run from the CHAMMI-75 repository, with the two corrections named in the
   [README](../README.md#2-scores-of-the-clean-models).
7. **Untrusted data.** Files from the bucket are data and are never executed. The CellPHIE pickle is unpickled once,
   in an isolated process, and converted to arrays + Parquet (`tools/cellphie_convert.py`).

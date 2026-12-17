# How to reproduce

The pipeline was run on one or two nodes with 8 × A100 80 GB each and a shared filesystem. All data paths are
relative to the project folder set in `configs/storage.toml` (`[project].root`). `tools/storage_guard.py`
refuses writes above the budgets set there; adjust them to your storage.

## Environments

- Training and data: Python 3.12, `requirements-train.txt`, in a venv **outside** the project folder (e.g.
  `../venvs/openmorph`).
- Evaluation: Python 3.11, `requirements-eval.txt` (the CHAMMI-75 benchmark scripts' torch pins), e.g.
  `../venvs/openmorph_eval`.
- A clone of the CHAMMI-75 repository at commit `b84a4ec` in `../venvs/refs/CHAMMI-75`. The evaluation runs its
  benchmark scripts from there, and `ref_ws.py` its trainer.

## Steps

```bash
# 1. Metadata and guidance (the guidance zip is never extracted), bucket inventory (anonymous S3 access)
bash scripts/fetch_meta_guidance.sh
python tools/s3_inventory.py ...                         # ETags = MD5 of each object
python tools/guidance_to_parquet.py --zip guidance/guidance.zip ...

# 2. Overlap and duplicates -> manifests/exclude_train_*.parquet
python -m openmorph.data.overlap ...
python scripts/build_exclusion_v2_candidate.py && python scripts/activate_exclusion_v2b.py
python -m openmorph.data.select --metadata ... --inventory ... --exclude-keys manifests/exclude_train_overlap.parquet --out ...

# 3. Images -> ~1 GB tar shards (streamed from the bucket), byte-offset index
python tools/pack_shards.py --keys <key list> --source s3://chammi-data/ --out shards/originals/<set> --files-per-shard 1600 --workers 48
python -m openmorph.data.tarindex ...

# 4. Training plan (applies the exclusion lists, drops copies of excluded files, checks shard coverage)
python -m openmorph.data.plan --run s_clean --index meta/tar_index_*.parquet
pytest tests/test_overlap.py                              # must pass before any training

# 5. Training (one node, 7 GPUs, global batch 3,584 for ViT-S / 1,792 for ViT-B)
torchrun --nproc_per_node 7 -m openmorph.train --run s_clean
torchrun --nproc_per_node 7 -m openmorph.train --run b_clean

# 6. Evaluation: the six benchmarks (packed to shards with scripts/pack_benchmarks.sh); the two
#    corrections named in the README are applied automatically
python -m openmorph.eval.run --run s_clean --model openmorph --model-path ckpts/s_clean/ckpt_final.pth \
    --bench CHAMMI HPAv23 idr0017 Jump-CP CELLPHIE rbc-mc
#    (scripts/eval_arm.sh runs the full chain on one GPU, including the IDR0017 image-group subsets)

# 7. Paired bootstrap contrasts and twin split
python -m openmorph.analysis.leakage --pair b_clean ref_morphem
python -m openmorph.analysis.leakage --vs b_small_leak b_small_clean b_small_clean_s1
```

`...` stands for arguments that depend on your paths; every tool prints its options with `--help`.

## Expected cost (A100 80 GB)

| Step | Time |
|---|---|
| ViT-S, full clean set, 100 epochs (`s_clean`) | ~77 h on 7 GPUs |
| ViT-B, full clean set, 100 epochs (`b_clean`) | ~4 days on 7 GPUs |
| ViT-S / ViT-B, small subset, 100 epochs | ~18 h / ~26 h on 7 GPUs |
| Full evaluation of one model (six benchmarks) | ~10 h on one GPU (IDR0017 alone ~8 h) |

The measured GPU hours of every run are logged by `tools/gpu_run.sh` / `tools/gpu_meter.py`.

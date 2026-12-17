"""Evaluate one model on the CHAMMI-75 benchmarks with the repo's own scripts (D-030).

Mirrors benchmarks/evaluate.py of the CHAMMI-75 repo (b84a4ec): the same scripts, steps and
arguments, with images read from the shards (openmorph.eval.step). Outputs go to
features/<run>/<bench>/ (scores in .../scores/). Wrap it in the GPU meter:

    tools/gpu_run.sh eval_ref_morphem eval --gpus 7 -- \
        python -m openmorph.eval.run --run ref_morphem --model MorphEm --bench CHAMMI HPAv23 ...

Deviations from evaluate.py (none changes a protocol):
  * batch sizes as in benchmark_config.yaml; DataLoader workers >= 4 where the script uses 0. Larger
    batches x workers filled the container's 4 GB /dev/shm on 2026-11-10 17:48 and crashed s_leak
  * CHAMMI kNN with faiss on CPU (use_gpu=False): exact L2 search either way
  * the CHAMMI scoring reads the file name the extraction script actually writes
    (pretrained_vit_features.npy; evaluate.py builds pretrained_<MODEL_TYPE>_features.npy, which only
    matches for MODEL_TYPE=vit)
  * BLAS/OpenMP threads capped (default 6) and the steps niced, so they do not starve training
  * the CellPHIE pickle is converted once in an isolated process (project rule 7) and served from
    the converted arrays (openmorph.eval.cellphie)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
B = os.path.join(ROOT, "benchmarks")
ORDER = ["CHAMMI", "rbc-mc", "idr0017", "CELLPHIE", "HPAv23", "Jump-CP"]


def embed_dim(model, mp):
    """Feature width per crop: Meta ViT-L 1024; our checkpoints by their training arch (D-067, ViT-B = 768);
    everything else (MorphEm, ViT-S) 384."""
    if model == "meta_vitl":
        return 1024
    if mp and ".pth" in mp:
        import torch
        from openmorph.models.vit import ARCHS
        sd = torch.load(mp.split("#")[0], map_location="cpu", weights_only=False)
        return ARCHS[sd.get("meta", {}).get("config", {}).get("arch", "vit_small")]["embed_dim"]
    return 384


def steps(bench, model, F, mp):
    """(bench-to-serve, working dir, script or code, args, guard bytes, min workers) per step."""
    mp = os.path.abspath(os.path.join(ROOT, mp)) if mp else mp   # scripts run from the repo folder
    mpa = ["--model_path", mp] if mp else []
    S = os.path.join(F, "scores")
    if bench == "CHAMMI":
        return [("CHAMMI", "CHAMMI", "feature_extraction.py",
                 ["--root_dir", f"{B}/CHAMMI", "--feat_dir", F, "--model", model, "--batch_size", "64"] + mpa, 4e9, 4),
                (None, ".", f"from CHAMMI.benchmark import run_benchmark; run_benchmark({B + '/CHAMMI'!r}, {S!r}, {F!r}, "
                            f"'pretrained_vit_features.npy', classifier='knn', use_gpu=False, knn_metric='l2')", [], 1e8, 0)]
    if bench == "HPAv23":
        return [("HPAv23", "HPAv23", "accelerate_hpa_features.py",
                 ["--model", model, "--image_folder", f"{B}/HPAv23", "--batch_size", "16", "--num_workers", "4",
                  "--output_folder", F] + mpa, 2e10, 0),
                (None, "HPAv23", "train_classification.py", ["-f", F, "-cc", "locations", "-uc", "challenge_cats"], 1e9, 0),
                (None, "HPAv23", "train_classification.py", ["-f", F, "-cc", "locations", "-uc", "unique_cats"], 1e9, 0),
                # evaluate.py passes "unique_cats", which the script does not recognise (it then uses the 19
                # challenge labels again); "all_unique_cats" is the value that selects the unique-label set
                (None, "HPAv23", "train_classification.py", ["-f", F, "-cc", "locations", "-uc", "all_unique_cats"], 1e9, 0)]
    if bench == "idr0017":
        return [("idr0017", "IDR0017", "feature_extraction.py",
                 ["--model_type", model, "--batch_size", "2048", "--images_folder", f"{B}/idr0017", "--output_folder", F,
                  "--num_workers", "4"] + mpa, 2e10, 0),
                (None, "IDR0017", "idr0017_benchmark.py",
                 ["--features_dir", F, "--metadata_path", f"{B}/idr0017/idr0017_meta.csv", "--save_dir", S], 1e9, 0)]
    if bench == "Jump-CP":
        return [("Jump-CP", "JUMPCP", "feature_extraction.py",
                 ["--root_dir", f"{B}/Jump-CP", "--feat_dir", F, "--model", model, "--batch_size", "16"] + mpa, 2e10, 4),
                # the aggregation script only knows its own model names and reads .npy features for "vit";
                # ours are .npy with 5 x embed_dim columns, i.e. its "vit" path (feature size passed explicitly)
                (None, "JUMPCP", "well_level_aggregation.py", ["--profiles", F, "--model", "vit", "--output_folder", S,
                                                               "--feature_size", str(5 * embed_dim(model, mp))], 5e9, 0),
                (None, "JUMPCP", "run_evaluation.py", ["--feat_dir", S, "--model", "vit", "--output_folder", S], 1e9, 0)]
    if bench == "rbc-mc":
        return [("rbc-mc", "RBC-MC", "extraction.py",
                 ["--model", model, "--output_folder", F, "--image_folder", f"{B}/rbc-mc"] + mpa, 2e9, 0),
                (None, "RBC-MC", "regression.py", ["--output_folder", S, "--pkl_path", f"{F}/embeddings.pkl"], 1e8, 0)]
    if bench == "CELLPHIE":
        return [("CELLPHIE", "CellPHIE", "extraction.py",
                 ["--model", model, "--image_folder", f"{B}/CELLPHIE", "--output_folder", F, "--num_workers", "4"] + mpa, 4e9, 0),
                (None, "CellPHIE", "classifier.py", ["--embedding_path", F, "--embed_dim", str(embed_dim(model, mp)), "--global_pca"], 1e8, 0)]
    raise SystemExit(f"unknown benchmark {bench}")


def sha16(path):
    if not path or not os.path.exists(path):
        return None
    if os.path.isdir(path):   # D-085: an exported release folder (hf_export): hash its weights file
        path = os.path.join(path, "model.safetensors")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output tag, e.g. ref_morphem, ref_meta_vitl, s_leak_e050")
    p.add_argument("--model", required=True, help="MorphEm | meta_vitl | openmorph | hf_export (D-085: --model-path = exported folder)")
    p.add_argument("--model-path", default="")
    p.add_argument("--bench", nargs="+", default=ORDER)
    p.add_argument("--from-step", type=int, default=0, help="skip the first N steps of the first benchmark")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=6, help="BLAS/OpenMP threads per step (training shares the CPUs)")
    p.add_argument("--nice", type=int, default=10, help="lower the evaluation's CPU priority below training")
    a = p.parse_args()
    os.nice(a.nice)
    p_threads = str(a.threads)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), PYTHONUNBUFFERED="1", TQDM_MININTERVAL="30",
               OMP_NUM_THREADS=p_threads, OPENBLAS_NUM_THREADS=p_threads, MKL_NUM_THREADS=p_threads,
               NUMEXPR_NUM_THREADS=p_threads, POLARS_MAX_THREADS=p_threads)
    for bi, bench in enumerate(a.bench):
        F = os.path.join(ROOT, "features", a.run, bench)
        weights = a.model_path or {"MorphEm": os.path.join(ROOT, "ckpts/ref_morphem/model.safetensors"),
                                   "meta_vitl": os.path.join(ROOT, "ckpts/ref_meta_vitl/channel_adaptive_dino_vitl16.pth")}.get(a.model)
        os.makedirs(os.path.join(F, "scores"), exist_ok=True)   # some scripts expect their output folder to exist
        for si, (serve, wd, script, args, gbytes, workers) in enumerate(steps(bench, a.model, F, a.model_path)):
            if bi == 0 and si < a.from_step:
                continue
            cmd = [sys.executable, "-m", "openmorph.eval.step", "--dir", wd, "--seed", str(a.seed),
                   "--guard-bytes", str(gbytes)]
            if serve:
                cmd += ["--bench", serve]
            if workers:
                cmd += ["--min-workers", str(workers)]
            # D-070 (owner 12-06): IDR0017 scoring with the control whitening in float64 for ViT-B checkpoints
            # (1,536-d early-fusion features: float32 eigenvalues < -1e-5 -> NaN effect sizes, as Meta ViT-L in D-038)
            if script == "idr0017_benchmark.py" and a.model == "openmorph" and embed_dim(a.model, os.path.join(ROOT, a.model_path or "")) == 768:
                cmd += ["--whiten-f64"]
            cmd += (["--script", script] if script.endswith(".py") else ["--code", script]) + ["--"] + args
            t0 = time.time()
            print(f"[eval] {a.run} {bench} step {si}: {' '.join(cmd[2:])}", flush=True)
            rc = subprocess.call(cmd, env=env, cwd=ROOT)
            print(f"[eval] {a.run} {bench} step {si}: exit {rc} after {time.time() - t0:.0f} s", flush=True)
            if rc != 0:
                print(f"[eval] stopping {bench}; continuing with the next benchmark", flush=True)
                break
        else:
            meta = {"run": a.run, "model": a.model, "bench": bench, "weights": weights, "weights_sha16": sha16(weights.split("#")[0]),
                    "repo": "CaicedoLab/CHAMMI-75@b84a4ec", "seed": a.seed, "git_commit": None,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(os.path.join(F, "eval_meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            print(f"[eval] {a.run} {bench}: done", flush=True)


if __name__ == "__main__":
    main()

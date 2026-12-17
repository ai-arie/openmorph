"""D-078 test A: warm start of the released MorphEm weights with the AUTHORS' whole pipeline (loader + trainer).

D-064 continued training from MorphEm's weights with OUR loader and trainer on MorphEm's data (plan s_full_leak):
CHAMMI-WTC fell 61.7 -> 54.1 within 5,000 it, while the same restart from our own weights cost 1.4. D-037 cleared the
trainer and D-052 / D-055 compared the loaders per sample, but the authors' loader was never run end to end. Here
everything that produces a batch or an update is the authors' code from the repo clone (MIT, b84a4ec,
../venvs/refs/CHAMMI-75), run in venvs/openmorph_eval (torch 2.4.1 / torchvision 0.19.1 = their pins):
  dataset/dataset.py IterableImageArchive (decode_image -> float16, get_crop_size, the GuidedCrop call, the
  `else: pass` whole-image fallback), dataset_functions get_proc_split / randomize (random.seed(42) at every epoch)
  / split_for_workers, main_dino.py TensorAugmentationDINO (ToTensor, SaturationNoiseInjector, PerImageNormalize,
  RandomResizedCrop bicubic antialias on float16, flips), DINOLoss, train_one_epoch (fp16 autocast + GradScaler,
  clip 3.0, EMA teacher), utils, vision_transformer; argument defaults of get_args_parser + execute.sh (lr 5e-5).
Replaced, only because the repo's inputs cannot exist here (inode rule: a ~5 TB zip, guidance as 1.6M+ files):
  * zipfile.ZipFile (inside their dataset module only) -> ShardArchive: infolist() gives one entry per file of the
    plan named CHAMMI-75_train/<study>/<row>.png; read() returns that file's original PNG bytes from our tar shards.
  * GuidedCrop -> ShardGuidedCrop: their __call__ line by line, but `possible_centroids` come from the plan's xy.npy
    (plan s_fullbg_leak = s_full_leak with guidance entry 0 KEPT, i.e. their raw list, D-036) instead of a
    .safetensors file per image; files without guidance are "not in data_paths" -> their whole-image fallback.
  * DataLoader batching: their DataLoader yields 512 per worker with prefetch 8 (~5.7 GB of float16 per rank through
    /dev/shm, which is 4 GB per node here); this loads `--load-batch` (32) per worker call, prefetch 2, and
    concatenates 512 // 32 of them per iteration (same samples per update, mixed over the 4 workers).
Warm start as D-064 (s_full_leak_ws_morphem): 7 GPUs x 512 (global 3,584), schedules of the 100-epoch run over
2,240 it per epoch (224,000 it), joined at it 156,800 (70 %); the released weights (backbone + head) into student and
teacher; fresh AdamW / GradScaler, so the LR is ramped linearly over the first 500 it; the DINO centre (not in the
file) is filled by 100 no-update batches. Teachers + students kept every 1,000 it (ckpt_itNNNNNN.pth, the first =
loaded weights + centre) and at the end (ckpt_stop_it161800.pth); CHAMMI of each by scripts/eval_ws_chammi.sh.
Never released (leak data; project rule 4 as amended by D-078).

    tools/gpu_run.sh s_full_leak_ws_ref train --gpus 0,...,6 -- torchrun --nproc_per_node 7 -m openmorph.ref_ws \
        --tag s_full_leak_ws_ref --plan s_fullbg_leak
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import types
from collections import OrderedDict

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REPO = os.path.join(os.path.dirname(ROOT), "venvs", "refs", "CHAMMI-75")
REF = os.path.join(REPO, "models", "dinov1")


# ----------------------------------------------------------------------------- storage substitutes
class _Info:
    __slots__ = ("filename",)

    def __init__(self, f):
        self.filename = f

    def is_dir(self):
        return False


def _row(name):
    return int(name.rsplit("/", 1)[1].split(".", 1)[0])


class ShardArchive:
    """Stands in for zipfile.ZipFile(<plan dir>) inside the repo's dataset module."""

    def __init__(self, path, mode="r"):
        self.index = np.load(os.path.join(path, "index.npy"), mmap_mode="r")
        self.studies = open(os.path.join(path, "studies.txt")).read().split()
        self.shards = [os.path.join(ROOT, s) for s in open(os.path.join(path, "shards.txt")).read().split()]
        self._fds = OrderedDict()

    def infolist(self):
        st = np.asarray(self.index["study"]).tolist()
        names = self.studies
        return [_Info(f"CHAMMI-75_train/{names[s]}/{i}.png") for i, s in enumerate(st)]

    def _fd(self, i):
        fd = self._fds.get(i)
        if fd is None:
            if len(self._fds) >= 128:
                os.close(self._fds.popitem(last=False)[1])
            fd = self._fds[i] = os.open(self.shards[i], os.O_RDONLY)
        else:
            self._fds.move_to_end(i)
        return fd

    def read(self, name):
        r = self.index[_row(name)]
        return os.pread(self._fd(int(r["shard"])), int(r["size"]), int(r["offset"]))

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def make_guided_crop(dt):
    """Subclass of the repo's GuidedCrop whose centroid lists come from the plan, not from one file per image."""

    class _Has:
        def __init__(self, ccount):
            self.ccount = ccount

        def __contains__(self, path):
            return self.ccount[_row(path)] > 0

    class ShardGuidedCrop(dt.GuidedCrop):
        def __init__(self, crop_size, crop_data):
            assert len(crop_size) == 2 and isinstance(crop_size[0], int) and isinstance(crop_size[1], int)
            self.crop_size = crop_size
            idx = np.load(os.path.join(crop_data, "index.npy"), mmap_mode="r")
            self.cstart = np.asarray(idx["cstart"])
            self.ccount = np.asarray(idx["ccount"])
            self.xy = np.load(os.path.join(crop_data, "xy.npy"), mmap_mode="r")
            self.data_paths = _Has(self.ccount)
            print(f"[ref_ws] guided crops from {crop_data}: {int((self.ccount > 0).sum()):,} files with centroids")

        def __call__(self, sample, sample_path):
            # = dataset_transforms.GuidedCrop.__call__ with load(f.read())["data"] replaced by the plan's list
            if sample_path in self.data_paths:
                i = _row(sample_path)
                image_height, image_width = sample.shape[1], sample.shape[2]
                cs, cc = int(self.cstart[i]), int(self.ccount[i])
                possible_centroids = torch.from_numpy(np.asarray(self.xy[cs:cs + cc], dtype=np.int64))
                chosen_centroid = possible_centroids[random.randint(0, possible_centroids.shape[0] - 1), :]
                x, y = chosen_centroid[0], chosen_centroid[1]
                crop_height, crop_width = self.crop_size[0], self.crop_size[1]
                x1, y1, x2, y2 = dt.get_crop_location(crop_height // 2, crop_width // 2, y, x, image_height, image_width)
                return sample[:, y1:y2, x1:x2]
            raise ValueError("Sample path is not in the guided crop data. Please check why this function was called.")

    return ShardGuidedCrop


def import_repo():
    w = types.ModuleType("wandb")
    w.init = w.watch = w.log = w.finish = lambda *a, **k: None
    sys.modules["wandb"] = w
    sys.path.insert(0, REF)
    sys.path.insert(0, REPO)
    import dataset.dataset as dd
    import dataset.dataset_transforms as dt
    dd.zipfile = types.SimpleNamespace(ZipFile=ShardArchive)
    dd.GuidedCrop = make_guided_crop(dt)
    import main_dino as M
    import utils as U
    import vision_transformer as vits
    from dataset import dataset_config
    from dataset.dataset_functions import get_proc_split, randomize, split_for_workers
    return dd, M, U, vits, dataset_config, (get_proc_split, randomize, split_for_workers)


class ChunkFeed:
    """`n` iterations of `per_it` samples, cut from the repo's DataLoader; a new pass (= their next epoch, same order
    because randomize reseeds 42) starts when one ends."""

    def __init__(self, make_loader, sub, n):
        self.make_loader, self.sub, self.n = make_loader, sub, n
        self.it, self.passes, self.loads = None, 0, 0

    def __len__(self):
        return self.n

    def _next(self):
        while True:
            if self.it is None:
                self.it = iter(self.make_loader())
            try:
                self.loads += 1
                return next(self.it)
            except StopIteration:
                self.it, self.passes = None, self.passes + 1

    def __iter__(self):
        for _ in range(self.n):
            # each part goes to the GPU at once, so its /dev/shm buffer is released (4 GB per node, shared with evals)
            parts = [[x.cuda() for x in self._next()] for _ in range(self.sub)]
            yield [torch.cat(x) for x in zip(*parts)]


def guard(nbytes, inodes, folder):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).wait_until_ok(need_bytes=nbytes, need_inodes=inodes, folder=folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="run name (torchrun 2.4 takes --run as its --run-path)")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--init-from", default="ckpts/ref_morphem/model.safetensors")
    ap.add_argument("--batch-per-gpu", type=int, default=512)
    ap.add_argument("--load-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--iters-per-epoch", type=int, default=2240, help="schedule of s_full_leak: 8,029,583 // 3,584")
    ap.add_argument("--start-it", type=int, default=156800)
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--keep-every", type=int, default=1000)
    ap.add_argument("--center-warmup", type=int, default=100)
    ap.add_argument("--lr-ramp", type=int, default=500)
    ap.add_argument("--no-save", action="store_true", help="smoke test: train, save nothing")
    a = ap.parse_args()
    assert a.batch_per_gpu % a.load_batch == 0 and a.iters % a.keep_every == 0

    dd, M, U, vits, dataset_config, (get_proc_split, randomize, split_for_workers) = import_repo()
    args = M.get_args_parser().parse_args([])
    args.arch, args.lr, args.batch_size_per_gpu = "vit_small", 5e-5, a.batch_per_gpu
    plan_dir = os.path.join(ROOT, "staging", "runs", a.plan)
    args.data_path = args.guided_crops_path = plan_dir
    args.guided_cropping = True
    U.init_distributed_mode(args)
    U.fix_random_seeds(args.seed)
    cudnn.benchmark = True
    rank, world = U.get_rank(), U.get_world_size()

    # ---- data: as the repo's train_dino(), guided-cropping branch
    transform = M.TensorAugmentationDINO(args.global_crops_scale, args.local_crops_scale, args.local_crops_number)
    config = dataset_config.DatasetConfig(
        args.data_path, split_fns=[get_proc_split, randomize, split_for_workers], num_procs=world, proc=rank,
        guided_crops_path=args.guided_crops_path, guided_crops_size=tuple(args.guided_crops_size), transform=transform,
        dataset_size=args.dataset_size, samples_per_epoch=1280000, shuffle_each_epoch=True, seed=42)
    dataset = dd.IterableImageArchive(config)
    make_loader = lambda: torch.utils.data.DataLoader(dataset=dataset, batch_size=a.load_batch, num_workers=a.workers,
                                                      worker_init_fn=dataset.worker_init_fn, drop_last=True,
                                                      prefetch_factor=2)

    # ---- models, loss, optimizer: as train_dino()
    student = vits.__dict__[args.arch](patch_size=args.patch_size, drop_path_rate=args.drop_path_rate)
    teacher = vits.__dict__[args.arch](patch_size=args.patch_size)
    embed_dim = student.embed_dim
    student = U.MultiCropWrapper(student, M.DINOHead(embed_dim, args.out_dim, use_bn=args.use_bn_in_head,
                                                     norm_last_layer=args.norm_last_layer))
    teacher = U.MultiCropWrapper(teacher, M.DINOHead(embed_dim, args.out_dim, args.use_bn_in_head))
    from safetensors.torch import load_file
    w = {(k if k.startswith("head.") else "backbone." + k): v for k, v in load_file(os.path.join(ROOT, a.init_from)).items()}
    student.load_state_dict(w, strict=True)
    teacher.load_state_dict(w, strict=True)
    student, teacher = student.cuda(), teacher.cuda()
    teacher_without_ddp = teacher
    student = nn.parallel.DistributedDataParallel(student, device_ids=[args.gpu])
    for p in teacher.parameters():
        p.requires_grad = False
    dino_loss = M.DINOLoss(args.out_dim, args.local_crops_number + 2, args.warmup_teacher_temp, args.teacher_temp,
                           args.warmup_teacher_temp_epochs, args.epochs).cuda()
    optimizer = torch.optim.AdamW(U.get_params_groups(student))
    fp16_scaler = torch.cuda.amp.GradScaler() if args.use_fp16 else None
    ipe = a.iters_per_epoch
    lr_full = U.cosine_scheduler(args.lr * (args.batch_size_per_gpu * world) / 256.0, args.min_lr, args.epochs, ipe,
                                 warmup_epochs=args.warmup_epochs)
    wd_full = U.cosine_scheduler(args.weight_decay, args.weight_decay_end, args.epochs, ipe)
    mom_full = U.cosine_scheduler(args.momentum_teacher, 1, args.epochs, ipe)
    s0 = a.start_it
    lr_full = lr_full.copy()
    if a.lr_ramp:
        lr_full[s0:s0 + a.lr_ramp] *= np.minimum(1.0, (np.arange(a.lr_ramp) + 1) / a.lr_ramp)

    ck = os.path.join(ROOT, "ckpts", a.tag)
    log_path = os.path.join(ROOT, "logs", "train", f"{a.tag}.jsonl")
    meta = {"run": a.tag, "trainer": "CHAMMI-75 repo (b84a4ec): dataset/ loader + models/dinov1 trainer; storage via "
            "openmorph.ref_ws ShardArchive / ShardGuidedCrop", "plan": a.plan, "init_from": a.init_from,
            "world": world, "batch_per_gpu": a.batch_per_gpu, "load_batch": a.load_batch, "workers": a.workers,
            "start_it": s0, "iters": a.iters, "iters_per_epoch": ipe, "lr_at_start": float(lr_full[s0 + a.lr_ramp]),
            "torch": torch.__version__, "use_fp16": bool(args.use_fp16), "seed": args.seed,
            "plan_meta": json.load(open(os.path.join(plan_dir, "plan.json"))),
            "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()
                     if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}}
    main_proc = U.is_main_process()
    if main_proc:
        os.makedirs(ck, exist_ok=True)
        with open(os.path.join(ROOT, "logs", "train", f"{a.tag}_meta.json"), "w") as f:
            json.dump(meta, f, indent=1, default=str)

    def save(name, it):
        if a.no_save or not main_proc:
            return
        guard(0.5e9, 2, "ckpts")
        sd = {"student": student.module.state_dict(), "teacher": teacher_without_ddp.state_dict(),
              "dino_loss": dino_loss.state_dict(), "it": it, "meta": meta}
        p = os.path.join(ck, name)
        torch.save(sd, p + ".tmp")
        os.replace(p + ".tmp", p)
        print(f"[ref_ws] saved {p}", flush=True)

    def log(rec):
        if main_proc:
            rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            if not a.no_save:
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            print(f"[ref_ws] {json.dumps(rec)}", flush=True)

    sub = a.batch_per_gpu // a.load_batch
    # ---- centre warm-up: no update; the loss call fills DINOLoss.center (as D-064)
    cw = ChunkFeed(make_loader, sub, a.center_warmup)
    student.eval(), teacher.eval()
    t0 = time.time()
    for j, images in enumerate(cw):
        images = [im.cuda(non_blocking=True) for im in images]
        with torch.no_grad(), torch.cuda.amp.autocast(fp16_scaler is not None):
            l = dino_loss(student(images), teacher(images[:2]), s0 // ipe).item()
        if j % 10 == 9 or j == a.center_warmup - 1:
            log({"it": s0, "phase": "center_warmup", "batch": j + 1, "loss": round(l, 5),
                 "samples_per_s": round((j + 1) * world * a.batch_per_gpu / (time.time() - t0), 1)})
    student.train()
    save(f"ckpt_it{s0:06d}.pth", s0)

    # ---- training: the repo's train_one_epoch over chunks of keep_every iterations. It indexes the schedules with
    # len(loader) * epoch + i; epoch = 1 (so freeze_last_layer = 1 does not apply, teacher temperature is constant 0.04)
    # and schedules sliced so that index keep_every + i = global iteration it0 + i.
    feed = ChunkFeed(make_loader, sub, a.keep_every)
    feed.it = cw.it                       # continue the same stream
    n = a.keep_every
    for it0 in range(s0, s0 + a.iters, n):
        t0 = time.time()
        sl = slice(it0 - n, it0 + n)
        stats = M.train_one_epoch(student, teacher, teacher_without_ddp, dino_loss, feed, optimizer, lr_full[sl],
                                  wd_full[sl], mom_full[sl], 1, fp16_scaler, args)
        it = it0 + n
        log({"it": it, **{k: round(float(v), 6) for k, v in stats.items()}, "passes": feed.passes,
             "samples_per_s": round(n * world * a.batch_per_gpu / (time.time() - t0), 1)})
        save(f"ckpt_stop_it{it:06d}.pth" if it == s0 + a.iters else f"ckpt_it{it:06d}.pth", it)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

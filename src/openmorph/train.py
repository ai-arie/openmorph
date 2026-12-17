"""DINO bag-of-channels pretraining (MorphEm's recipe), DDP on one node, bf16.

    tools/gpu_run.sh <run> train -- torchrun --nproc_per_node 8 -m openmorph.train --run <run>

Config = configs/recipe_morphem.yaml, overridden by configs/runs/<run>.yaml, overridden by
--set key=value. Data = the run's plan (python -m openmorph.data.plan --run <run> ...).
Training logic follows facebookresearch/dino main_dino.py as used by MorphEm (CHAMMI-75 repo
b84a4ec, models/dinov1): cosine LR with linear warm-up and the linear scaling rule
(lr * global batch / 256), cosine weight decay 0.04 -> 0.4, teacher momentum 0.996 -> 1,
per-parameter gradient clipping, last layer frozen in epoch 0, centering with momentum 0.9.
One "epoch" = one pass over the plan's files (D-025). With samples_per_decode k > 1 the loader
draws k samples per decoded file, so one data pass covers k epochs' worth of samples.

Writes (all guarded): ckpts/<run>/ckpt_last{0,1,2}.pth rolling, ckpt_eXXX.pth at each 10 % of
training, ckpt_final.pth; logs/train/<run>.jsonl (append-only); logs/tb/<run>/ (TensorBoard);
logs/train/<run>_meta.json (git/code hash, config hash, key-list and exclusion hashes, seed).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import socket
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml

from openmorph.data.dataset import MODES, DinoShards
from openmorph.models.vit import ARCHS, DINOHead, MultiCropWrapper, build_vit

ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ----------------------------------------------------------------------------- config / meta
def load_config(run, sets=()):
    with open(os.path.join(ROOT, "configs", "recipe_morphem.yaml")) as f:
        cfg = yaml.safe_load(f)
    p = os.path.join(ROOT, "configs", "runs", f"{run}.yaml")
    if os.path.exists(p):
        with open(p) as f:
            cfg.update(yaml.safe_load(f) or {})
    for s in sets:
        k, v = s.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["run"] = run
    return cfg


def code_hash():
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(ROOT, "src", "openmorph", "**", "*.py"), recursive=True)):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def guard(nbytes, inodes, folder):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from storage_guard import Guard
    Guard.from_config(os.path.join(ROOT, "configs", "storage.toml")).wait_until_ok(need_bytes=nbytes, need_inodes=inodes, folder=folder)


# ----------------------------------------------------------------------------- DINO pieces
def cosine_scheduler(base, final, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0.0):
    warmup = np.linspace(start_warmup_value, base, int(warmup_epochs * niter_per_ep)) if warmup_epochs > 0 else np.array([])
    iters = np.arange(epochs * niter_per_ep - len(warmup))
    sched = final + 0.5 * (base - final) * (1 + np.cos(np.pi * iters / len(iters)))
    return np.concatenate((warmup, sched))


class DINOLoss(nn.Module):
    def __init__(self, out_dim, ncrops, teacher_temp, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.ncrops, self.tt, self.st, self.cm = ncrops, teacher_temp, student_temp, center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_out, teacher_out):
        s = F.log_softmax(student_out.float() / self.st, dim=-1).chunk(self.ncrops)   # once per crop
        t = F.softmax((teacher_out.float() - self.center) / self.tt, dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for iq, q in enumerate(t):
            for v in range(len(s)):
                if v == iq:
                    continue
                total = total + torch.sum(-q * s[v], dim=-1).mean()
                n += 1
        self.update_center(teacher_out.float())
        return total / n

    @torch.no_grad()
    def update_center(self, t):
        c = t.sum(0, keepdim=True)
        dist.all_reduce(c)
        c = c / (len(t) * dist.get_world_size())
        self.center = self.center * self.cm + c * (1 - self.cm)


def params_groups(model):
    reg, noreg = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (noreg if n.endswith(".bias") or p.ndim == 1 else reg).append(p)
    return [{"params": reg}, {"params": noreg, "weight_decay": 0.0}]


def clip_gradients(model, clip):
    """Per-parameter clipping as DINO's utils.clip_gradients, batched with foreach ops."""
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads)
    coefs = [torch.clamp(clip / (n + 1e-6), max=1.0) for n in norms]
    torch._foreach_mul_(grads, coefs)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.run, a.set)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    seed = int(cfg["seed"])
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main_proc = rank == 0
    run = cfg["run"]

    # data
    k = int(cfg.get("samples_per_decode", 1))
    # D-057: data_seed (default = seed) drives only the data order and augmentation RNG; set it to move a resumed run
    # off a data order that reproducibly collapsed (s_clean_s2). Weights/optimizer come from the checkpoint.
    data_seed = int(cfg.get("data_seed", seed))
    ds = DinoShards(cfg.get("plan", run), rank, world, data_seed, n_local=cfg["local_crops_number"],
                    global_scale=tuple(cfg["global_crops_scale"]), local_scale=tuple(cfg["local_crops_scale"]),
                    samples_per_decode=k, shuffle_buffer=int(cfg["shuffle_buffer"]),
                    crop_fallback=cfg.get("crop_fallback", "random"), saturation_noise=cfg.get("saturation_noise", True),
                    guided_crops=cfg.get("guided_crops", True), fixed_crops=cfg.get("fixed_crops", False),
                    float_views=cfg.get("float_views", False))
    B = int(cfg["batch_size_per_gpu"])
    sub = int(cfg.get("sub_batches", 4))
    assert B % sub == 0
    loader_kw = dict(batch_size=B // sub, num_workers=int(cfg["num_workers"]), pin_memory=True, drop_last=True,
                     prefetch_factor=int(cfg.get("prefetch_factor", 2)), persistent_workers=False)
    n_files = len(ds.index)
    # D-063: sched_files pins the schedule (epoch length) to another plan's file count; default = this plan's
    iters_per_epoch = int(cfg.get("sched_files") or n_files) // (world * B)   # one MorphEm epoch = one pass over the files
    epochs = int(cfg["epochs"])
    total_iters = epochs * iters_per_epoch
    max_steps = int(cfg.get("max_steps") or total_iters)
    # precision (D-033 ablation): "bf16" (default, autocast as in every run so far) or "tf32" (no autocast,
    # all tensors fp32, TF32 matmuls / convolutions)
    precision = cfg.get("precision", "bf16")
    assert precision in ("bf16", "tf32"), precision
    use_bf16 = precision == "bf16"
    if not use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # model
    student = MultiCropWrapper(build_vit(cfg["arch"], cfg["drop_path_rate"], cfg["patch_size"]),
                               DINOHead(ARCHS[cfg["arch"]]["embed_dim"], cfg["out_dim"], cfg["norm_last_layer"]))
    teacher = MultiCropWrapper(build_vit(cfg["arch"], 0.0, cfg["patch_size"]),
                               DINOHead(ARCHS[cfg["arch"]]["embed_dim"], cfg["out_dim"]))
    student, teacher = student.to(dev), teacher.to(dev)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    student = nn.parallel.DistributedDataParallel(student, device_ids=[local])
    s_params = [p.detach() for p in student.module.parameters()]
    t_params = list(teacher.parameters())
    ncrops = 2 + int(cfg["local_crops_number"])
    dino_loss = DINOLoss(cfg["out_dim"], ncrops, cfg["teacher_temp"]).to(dev)
    # D-069: optional teacher-temperature warm-up as DINO's main_dino.py (per epoch, linear from warmup_teacher_temp to
    # teacher_temp over warmup_teacher_temp_epochs, then constant). Off unless warmup_teacher_temp_epochs > 0, so every
    # earlier run (MorphEm: no warm-up, constant 0.04) is unchanged.
    wtt_ep = int(cfg.get("warmup_teacher_temp_epochs") or 0)
    tt_s = None
    if wtt_ep > 0:
        tt_s = np.concatenate((np.linspace(float(cfg["warmup_teacher_temp"]), float(cfg["teacher_temp"]), wtt_ep),
                               np.ones(max(0, epochs - wtt_ep)) * float(cfg["teacher_temp"])))
    opt = torch.optim.AdamW(params_groups(student), fused=True)
    lr_s = cosine_scheduler(cfg["lr"] * world * B / 256.0, cfg["min_lr"], epochs, iters_per_epoch, cfg["warmup_epochs"])
    wd_s = cosine_scheduler(cfg["weight_decay"], cfg["weight_decay_end"], epochs, iters_per_epoch)
    mom_s = cosine_scheduler(cfg["momentum_teacher"], 1.0, epochs, iters_per_epoch)

    # resume
    ck_dir = os.path.join(ROOT, "ckpts", run)
    start_it = 0
    last = sorted(glob.glob(os.path.join(ck_dir, "ckpt_last*.pth")), key=os.path.getmtime)
    if last and cfg.get("resume", True):
        sd = torch.load(last[-1], map_location=dev, weights_only=False)
        student.module.load_state_dict(sd["student"])
        teacher.load_state_dict(sd["teacher"])
        opt.load_state_dict(sd["optimizer"])
        dino_loss.center.copy_(sd["center"])
        start_it = sd["it"]
        if main_proc:
            print(f"[train] resumed from {last[-1]} at iteration {start_it}", flush=True)
    # D-064 warm start (diagnostic; every key off by default). On a fresh start (no ckpt_last*), init_from loads ONE
    # set of weights into student AND teacher: a MorphEm-style .safetensors (backbone keys bare, head.* as ours) or one
    # of our .pth (its teacher). ws_start_it = the schedule position to join (LR / WD / momentum / data pass);
    # ws_center_warmup_iters = no-update batches that fill the DINO centre (MorphEm's file has none) and log the loss
    # of the loaded weights on our data stream; ws_lr_ramp_iters = linear LR ramp after the jump (fresh AdamW moments).
    ws_start = int(cfg.get("ws_start_it") or 0)
    cw_left = 0
    if cfg.get("init_from") and start_it == 0:
        src = os.path.join(ROOT, cfg["init_from"])
        if src.endswith(".safetensors"):
            from safetensors.torch import load_file
            w = {(kk if kk.startswith("head.") else "backbone." + kk): v for kk, v in load_file(src).items()}
        else:
            w = torch.load(src, map_location="cpu", weights_only=False)["teacher"]
        student.module.load_state_dict(w, strict=True)
        teacher.load_state_dict(w, strict=True)
        start_it = ws_start
        cw_left = int(cfg.get("ws_center_warmup_iters") or 0)
        if main_proc:
            print(f"[train] warm start from {src} at iteration {start_it}, centre warm-up {cw_left} batches", flush=True)
    ws_ramp = int(cfg.get("ws_lr_ramp_iters") or 0)
    keep_every = int(cfg.get("keep_every_iters") or 0)

    # meta + logs
    os.makedirs(os.path.join(ROOT, "logs", "train"), exist_ok=True)
    plan_meta = json.load(open(os.path.join(ROOT, "staging", "runs", cfg.get("plan", run), "plan.json")))
    meta = {"run": run, "host": socket.gethostname(), "world": world, "torch": torch.__version__,
            "code_sha16": code_hash(), "git_commit": None, "config": cfg,
            "config_sha16": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16],
            "key_list_sha16": plan_meta["key_list_sha16"], "exclusions": plan_meta["exclusions"], "seed": seed,
            "files": n_files, "iters_per_epoch": iters_per_epoch, "total_iters": total_iters,
            "global_batch": world * B, "base_lr_scaled": float(lr_s.max())}
    log_path = os.path.join(ROOT, "logs", "train", f"{run}.jsonl")
    tb = None
    if main_proc:
        with open(os.path.join(ROOT, "logs", "train", f"{run}_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[train] {json.dumps({k: meta[k] for k in ('files', 'iters_per_epoch', 'total_iters', 'global_batch', 'base_lr_scaled')})}", flush=True)
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(os.path.join(ROOT, "logs", "tb", run))
        except Exception as e:  # noqa: BLE001
            print(f"[train] no TensorBoard: {e}", flush=True)

    def save(name, it):
        if not main_proc:
            return
        sd = {"student": student.module.state_dict(), "teacher": teacher.state_dict(), "optimizer": opt.state_dict(),
              "center": dino_loss.center, "it": it, "epoch": it / iters_per_epoch, "meta": meta}
        guard(1.5e9, 2, "ckpts")
        os.makedirs(ck_dir, exist_ok=True)
        p = os.path.join(ck_dir, name)
        torch.save(sd, p + ".tmp")
        os.replace(p + ".tmp", p)
        print(f"[train] saved {p}", flush=True)

    tenth = max(1, total_iters // 10)
    ckpt_every = int(cfg.get("ckpt_every_iters") or iters_per_epoch)
    log_every = int(cfg.get("log_every", 20))
    it = start_it
    data_pass = start_it // max(1, iters_per_epoch * k)
    mode_counts = torch.zeros(len(ds.studies), len(MODES), dtype=torch.long, device=dev)
    t_last, t_data, t_step, n_log = time.time(), 0.0, 0.0, 0
    stop = False
    eps = 1e-7
    while it < max_steps and not stop:
        ds.set_epoch(data_pass)
        loader = torch.utils.data.DataLoader(ds, **loader_kw)
        parts = []
        t0 = time.time()
        for g, l, st, study, mode in loader:
            parts.append((g, l, st, study, mode))
            if len(parts) < sub:
                continue
            g, l, st, study, mode = (torch.cat(x) for x in zip(*parts))
            parts = []
            if it >= max_steps:
                break
            t1 = time.time()
            epoch = it // iters_per_epoch
            for i, pg in enumerate(opt.param_groups):
                pg["lr"] = lr_s[min(it, len(lr_s) - 1)] * (min(1.0, (it - ws_start + 1) / ws_ramp) if ws_ramp else 1.0)
                if i == 0:
                    pg["weight_decay"] = wd_s[min(it, len(wd_s) - 1)]
            g = g.to(dev, non_blocking=True)
            l = l.to(dev, non_blocking=True)
            st = st.to(dev, non_blocking=True)
            mean = st[:, 0].view(-1, 1, 1, 1)
            inv = torch.rsqrt(st[:, 1].view(-1, 1, 1, 1) ** 2 + eps)
            g = (g.float() - mean) * inv
            l = (l.float() - mean) * inv
            crops = [g[:, i:i + 1] for i in range(2)] + [l[:, i:i + 1] for i in range(l.shape[1])]
            if cw_left > 0:   # D-064 centre warm-up: no update, the loss call fills the centre
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    wl = dino_loss(student.module(crops), teacher(crops[:2])).item()
                cw_left -= 1
                if main_proc:
                    with open(log_path, "a") as f:
                        f.write(json.dumps({"it": it, "phase": "center_warmup", "left": cw_left, "loss": round(wl, 5),
                                            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                if cw_left == 0:
                    save(f"ckpt_it{it:06d}.pth", it)
                t0 = time.time()
                continue
            if tt_s is not None:
                dino_loss.tt = float(tt_s[min(epoch, len(tt_s) - 1)])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                t_out = teacher(crops[:2])
                s_out = student(crops)
            loss = dino_loss(s_out, t_out)
            if not math.isfinite(loss.item()):
                print(f"[train] loss is {loss.item()}, stopping", flush=True)
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["clip_grad"]:
                clip_gradients(student.module, cfg["clip_grad"])
            if epoch < cfg["freeze_last_layer"]:
                for n, p in student.module.named_parameters():
                    if "last_layer" in n:
                        p.grad = None
            opt.step()
            with torch.no_grad():
                m = float(mom_s[min(it, len(mom_s) - 1)])
                torch._foreach_mul_(t_params, m)
                torch._foreach_add_(t_params, s_params, alpha=1 - m)
            mode_counts.index_put_((study.to(dev), mode.to(dev)), torch.ones_like(study, device=dev), accumulate=True)
            it += 1
            t_data += t1 - t0
            n_log += 1
            if it % log_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                dt = now - t_last
                rec = {"it": it, "epoch": round(it / iters_per_epoch, 4), "loss": round(loss.item(), 5),
                       "lr": float(opt.param_groups[0]["lr"]), "wd": float(opt.param_groups[0]["weight_decay"]),
                       "mom": float(m), **({"tt": dino_loss.tt} if tt_s is not None else {}), "samples_per_s": round(world * B * n_log / dt, 1),
                       "data_wait_frac": round(t_data / dt, 3), "mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if main_proc:
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[train] {json.dumps(rec)}", flush=True)
                    if tb:
                        for kk in ("loss", "lr", "wd", "mom", "samples_per_s", "data_wait_frac"):
                            tb.add_scalar(kk, rec[kk], it)
                t_last, t_data, n_log = now, 0.0, 0
            if it % ckpt_every == 0 and it < max_steps:
                save(f"ckpt_last{(it // ckpt_every) % 3}.pth", it)
            if keep_every and (it - ws_start) % keep_every == 0 and it < max_steps:
                save(f"ckpt_it{it:06d}.pth", it)
            if it % tenth == 0 and it < total_iters:
                save(f"ckpt_e{it * 100 // total_iters:03d}pct.pth", it)
            t0 = time.time()
        data_pass += 1

    # per-study crop modes, summed over ranks
    dist.all_reduce(mode_counts)
    if main_proc:
        mc = mode_counts.cpu().numpy()
        rec = {"it": it, "crop_modes": {s: dict(zip(MODES, map(int, mc[i]))) for i, s in enumerate(ds.studies) if mc[i].sum()},
               "crop_modes_total": dict(zip(MODES, map(int, mc.sum(0))))}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[train] crop modes: {rec['crop_modes_total']}", flush=True)
    if not stop:
        save("ckpt_final.pth" if it >= total_iters else f"ckpt_stop_it{it}.pth", it)
    if tb:
        tb.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""GPU-hour meter: counts the GPU time a project actually uses, not idle time.

It samples `nvidia-smi` every few seconds and writes one CSV row per GPU per sample.
Three numbers come out of the samples (see docs/05_GPU_ACCOUNTING.md):

  allocated GPU-h  - a tracked process held the GPU (idle or not)
  active GPU-h     - a tracked process held the GPU AND utilisation >= threshold  <- headline
  weighted GPU-h   - allocated time weighted by utilisation (util% / 100)

Subcommands
  record   meter one process tree until it exits      (used by tools/gpu_run.sh)
  watch    meter all GPU processes of the current user (fallback for interactive work)
  summary  aggregate CSVs by tag or phase, with de-duplicated grand totals
  ledger   write docs/GPU_LEDGER.md from the CSVs

Only the standard library is used, so it runs in any Python 3.8+ environment.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict

FIELDS = ["ts", "tag", "phase", "host", "gpu", "uuid", "util", "mem_mib",
          "attributed", "active", "mode"]


# ---------------------------------------------------------------- sampling
def _nvsmi(args):
    out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "nvidia-smi failed")
    rows = []
    for line in out.stdout.strip().splitlines():
        if line.strip():
            rows.append([c.strip() for c in line.split(",")])
    return rows


def query_gpus():
    rows = _nvsmi(["--query-gpu=index,uuid,utilization.gpu,memory.used",
                   "--format=csv,noheader,nounits"])
    gpus = []
    for idx, uuid, util, mem in rows:
        gpus.append({"index": int(idx), "uuid": uuid,
                     "util": _num(util), "mem": _num(mem)})
    return gpus


def query_apps():
    """Return {gpu_uuid: [pid, ...]} for running compute processes."""
    try:
        rows = _nvsmi(["--query-compute-apps=pid,gpu_uuid",
                       "--format=csv,noheader,nounits"])
    except RuntimeError:
        return {}
    apps = defaultdict(list)
    for row in rows:
        if len(row) >= 2 and row[0].isdigit():
            apps[row[1]].append(int(row[0]))
    return apps


def _num(s):
    try:
        return float(s)
    except ValueError:  # "[N/A]" etc.
        return 0.0


# ---------------------------------------------------------------- process trees
def _ppid_map():
    m = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
            # the command name may contain spaces/parentheses: split after the last ')'
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            m[int(d)] = ppid
        except (OSError, IndexError, ValueError):
            continue
    return m


def descendants(root):
    m = _ppid_map()
    children = defaultdict(list)
    for pid, ppid in m.items():
        children[ppid].append(pid)
    out, stack = {root}, [root]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def user_pids(uid):
    pids = set()
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid == uid:
                    pids.add(int(d))
            except OSError:
                pass
    return pids


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie child still "exists"; treat it as finished
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def parse_gpu_list(s):
    if not s:
        return None
    s = s.strip()
    if s in ("", "all"):
        return None
    out = set()
    for part in s.split(","):
        part = part.strip()
        if part.isdigit():
            out.add(int(part))
        elif part:
            out.add(part)  # a UUID in CUDA_VISIBLE_DEVICES
    return out


def in_candidates(gpu, candidates):
    return candidates is None or gpu["index"] in candidates or gpu["uuid"] in candidates


# ---------------------------------------------------------------- one sample
def sample_rows(tracked, candidates, threshold, tag, phase, attribution):
    gpus = query_gpus()
    apps = query_apps()
    ts = time.time()
    host = socket.gethostname()
    rows = []
    for g in gpus:
        pids = apps.get(g["uuid"], [])
        visible = [p for p in pids if os.path.exists(f"/proc/{p}")]
        if attribution == "pids":
            attributed, mode = any(p in tracked for p in pids), "pids"
        elif attribution == "devices":
            attributed, mode = in_candidates(g, candidates) and g["util"] > 0, "devices"
        else:  # auto
            if visible:
                attributed, mode = any(p in tracked for p in visible), "pids"
            else:
                # PIDs hidden (e.g. container PID namespace): fall back to the
                # GPUs this job was given, counting only while they are busy.
                attributed = in_candidates(g, candidates) and (g["util"] > 0 or bool(pids))
                mode = "devices"
        active = attributed and g["util"] >= threshold
        rows.append({"ts": f"{ts:.1f}", "tag": tag, "phase": phase, "host": host,
                     "gpu": g["index"], "uuid": g["uuid"], "util": f"{g['util']:.0f}",
                     "mem_mib": f"{g['mem']:.0f}", "attributed": int(attributed),
                     "active": int(active), "mode": mode})
    return rows


def _open_log(outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    path = os.path.join(outdir, f"{safe}__{stamp}__{os.getpid()}.csv")
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    f.flush()
    return path, f, w


def _loop(args, get_tracked, keep_going):
    if shutil.which("nvidia-smi") is None:
        print("[gpu_meter] nvidia-smi not found; not metering", file=sys.stderr)
        return 0
    candidates = parse_gpu_list(args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    path, f, w = _open_log(args.out, args.tag)
    print(f"[gpu_meter] logging to {path}", file=sys.stderr)
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        while not stop["flag"] and keep_going():
            try:
                for r in sample_rows(get_tracked(), candidates, args.threshold,
                                     args.tag, args.phase, args.attribution):
                    w.writerow(r)
                f.flush()
            except Exception as e:  # never kill the job because metering hiccuped
                print(f"[gpu_meter] sample failed: {e}", file=sys.stderr)
            # sleep in small steps so we notice the job ending quickly
            end = time.time() + args.interval
            while time.time() < end and not stop["flag"] and keep_going():
                time.sleep(min(1.0, args.interval))
        # one last sample so short jobs are not under-counted
        try:
            for r in sample_rows(get_tracked(), candidates, args.threshold,
                                 args.tag, args.phase, args.attribution):
                w.writerow(r)
        except Exception:
            pass
    finally:
        f.close()
    return 0


def cmd_record(args):
    root = args.pid
    seen = set()

    def get_tracked():
        # rescan every sample: launchers like torchrun spawn workers after a delay.
        # Keep earlier PIDs too, in case a worker was re-parented.
        seen.update(descendants(root))
        return seen
    return _loop(args, get_tracked, lambda: pid_alive(root))


def cmd_watch(args):
    uid = os.getuid()
    return _loop(args, lambda: user_pids(uid), lambda: True)


# ---------------------------------------------------------------- aggregation
def load_rows(paths):
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                r["_file"] = p
                yield r


def _expand(dir_or_files):
    paths = []
    for d in dir_or_files:
        paths += sorted(glob.glob(os.path.join(d, "*.csv"))) if os.path.isdir(d) else [d]
    return paths


def aggregate(paths, by, interval_cap):
    """Per-group seconds. dt for a row = time since the previous sample of the same
    GPU in the same file, capped so a paused meter never inflates the count."""
    per = defaultdict(lambda: {"active": 0.0, "alloc": 0.0, "weighted": 0.0,
                               "gpus": set(), "t0": None, "t1": None})
    last = {}
    iv_active, iv_alloc = defaultdict(list), defaultdict(list)  # (host, gpu) -> [(start, end)]
    for r in load_rows(paths):
        ts = float(r["ts"])
        key = (r["_file"], r["host"], r["gpu"])
        prev = last.get(key)
        last[key] = ts
        if prev is None:
            continue
        step = min(ts - prev, interval_cap)
        if step <= 0:
            continue
        g = per[r[by]]
        g["t0"] = ts - step if g["t0"] is None else min(g["t0"], ts - step)
        g["t1"] = ts if g["t1"] is None else max(g["t1"], ts)
        dev = (r["host"], r["gpu"])
        if r["attributed"] == "1":
            g["alloc"] += step
            g["weighted"] += step * float(r["util"]) / 100.0
            g["gpus"].add(f"{r['host']}:{r['gpu']}")
            iv_alloc[dev].append((ts - step, ts))
        if r["active"] == "1":
            g["active"] += step
            iv_active[dev].append((ts - step, ts))
    totals = {"active_dedup_h": _union_seconds(iv_active) / 3600,
              "alloc_dedup_h": _union_seconds(iv_alloc) / 3600}
    return per, totals


def _union_seconds(intervals_by_dev):
    """Total length of the union of intervals, per device, summed over devices.
    Two logs covering the same GPU at the same time (e.g. `watch` plus a wrapped
    job) are therefore counted once in the project total."""
    total = 0.0
    for ivs in intervals_by_dev.values():
        ivs.sort()
        cur_s, cur_e = None, None
        for s, e in ivs:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    total += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            total += cur_e - cur_s
    return total


def _table(per, by):
    lines = [f"| {by} | active GPU-h | allocated GPU-h | util-weighted GPU-h | GPUs | wall-clock h | first seen |",
             "|---|---:|---:|---:|---:|---:|---|"]
    tot = [0.0, 0.0, 0.0]
    for k in sorted(per, key=lambda k: per[k]["t0"] or 0):
        g = per[k]
        a, al, w = g["active"] / 3600, g["alloc"] / 3600, g["weighted"] / 3600
        tot[0] += a; tot[1] += al; tot[2] += w
        wall = ((g["t1"] or 0) - (g["t0"] or 0)) / 3600
        first = dt.datetime.fromtimestamp(g["t0"]).strftime("%Y-%m-%d %H:%M") if g["t0"] else ""
        lines.append(f"| {k} | {a:.2f} | {al:.2f} | {w:.2f} | {len(g['gpus'])} | {wall:.2f} | {first} |")
    lines.append(f"| **sum** | **{tot[0]:.2f}** | **{tot[1]:.2f}** | **{tot[2]:.2f}** | | | |")
    return "\n".join(lines)


def cmd_summary(args):
    paths = _expand(args.paths)
    if not paths:
        print("no CSV logs found", file=sys.stderr)
        return 1
    per, totals = aggregate(paths, args.by, args.interval_cap)
    print(_table(per, args.by))
    print()
    print(f"Project total, de-duplicated across overlapping logs: "
          f"**{totals['active_dedup_h']:.2f} active GPU-h** "
          f"({totals['alloc_dedup_h']:.2f} allocated GPU-h)")
    return 0


def cmd_ledger(args):
    paths = _expand(args.paths)
    if not paths:
        print("no CSV logs found", file=sys.stderr)
        return 1
    by_phase, totals = aggregate(paths, "phase", args.interval_cap)
    by_tag, _ = aggregate(paths, "tag", args.interval_cap)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    text = f"""# GPU Ledger

*Generated by `python tools/gpu_meter.py ledger logs/gpu/ --out docs/GPU_LEDGER.md` on {now}. Do not edit by hand.*

Definitions are in [05_GPU_ACCOUNTING.md](05_GPU_ACCOUNTING.md). The headline number is **active GPU-hours**: time a project process held a GPU while utilisation was at or above the threshold.

## Project total

| Metric | GPU-hours |
|---|---:|
| **Active (headline)** | **{totals['active_dedup_h']:.2f}** |
| Allocated (held, incl. idle) | {totals['alloc_dedup_h']:.2f} |

## By phase

{_table(by_phase, "phase")}

## By run

{_table(by_tag, "tag")}
"""
    with open(args.out, "w") as f:
        f.write(text)
    print(f"wrote {args.out}")
    return 0


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--tag", required=True, help="run name, e.g. grid_M_d100")
        sp.add_argument("--phase", default="unspecified",
                        help="plan phase: access|data|model|gate|grid|eval|ablation|release|interactive")
        sp.add_argument("--interval", type=float, default=10.0, help="seconds between samples")
        sp.add_argument("--threshold", type=float, default=5.0, help="utilisation %% counted as active")
        sp.add_argument("--gpus", default=None, help="GPU indices/UUIDs given to the job (default: CUDA_VISIBLE_DEVICES, else all)")
        sp.add_argument("--attribution", choices=["auto", "pids", "devices"], default="auto")
        sp.add_argument("--out", default="logs/gpu", help="directory for CSV logs")

    r = sub.add_parser("record", help="meter a process tree until it exits")
    common(r)
    r.add_argument("--pid", type=int, required=True)
    r.set_defaults(func=cmd_record)

    w = sub.add_parser("watch", help="meter all of this user's GPU processes until stopped")
    common(w)
    w.set_defaults(func=cmd_watch)

    for name, fn, extra in (("summary", cmd_summary, None), ("ledger", cmd_ledger, "out")):
        s = sub.add_parser(name)
        s.add_argument("paths", nargs="+", help="log directory or CSV files")
        s.add_argument("--interval-cap", type=float, default=60.0,
                       help="max seconds credited between two samples (guards against gaps)")
        if name == "summary":
            s.add_argument("--by", choices=["tag", "phase"], default="tag")
        else:
            s.add_argument("--out", default="docs/GPU_LEDGER.md")
        s.set_defaults(func=fn)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Storage guard: keeps the project inside its byte and inode budgets.

Every step that writes data calls `ensure()` first. If the write would push the
project, or one of its folders, past the configured limits, `ensure()` raises
StorageBudgetExceeded and nothing is written.

Library use
    from storage_guard import Guard, StorageBudgetExceeded
    g = Guard.from_config("configs/storage.toml")
    g.ensure(need_bytes=1.2e9, need_inodes=1, folder="shards/originals")
    g.wait_until_ok(need_bytes=..., folder=..., poll_s=600)   # pause instead of failing

CLI
    python tools/storage_guard.py status            # usage table, exit 1 if over 'stop'
    python tools/storage_guard.py check --need 50G --inodes 10 --folder shards/crops
    python tools/storage_guard.py watch --every 900 # log a line to logs/storage/usage.log

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field

UNITS = {"": 1, "B": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
         "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12,
         "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}


class StorageBudgetExceeded(RuntimeError):
    pass


def parse_size(s) -> float:
    if isinstance(s, (int, float)):
        return float(s)
    m = re.fullmatch(r"\s*([0-9.]+(?:e[0-9]+)?)\s*([a-zA-Z]*)\s*", str(s))
    if not m or m.group(2).upper() not in UNITS:
        raise ValueError(f"bad size: {s!r}")
    return float(m.group(1)) * UNITS[m.group(2).upper()]


def human(n: float) -> str:
    for unit, f in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n) >= f:
            return f"{n / f:.2f} {unit}"
    return f"{n:.0f} B"


@dataclass
class Usage:
    bytes: float
    inodes: int
    per_folder: dict = field(default_factory=dict)   # folder -> [bytes, inodes]
    fs_free_bytes: float = float("inf")
    measured_at: float = 0.0


class Guard:
    def __init__(self, cfg: dict, root: str | None = None):
        self.cfg = cfg
        self.root = os.path.abspath(root or cfg["project"]["root"])
        b = cfg["budget"]
        self.budget_bytes = parse_size(b["bytes"])
        self.budget_inodes = int(b["inodes"])
        self.warn = float(b.get("warn", 0.75))
        self.stop = float(b.get("stop", 0.85))
        self.min_free_fs = parse_size(b.get("min_free_fs_bytes", 0))
        u = cfg.get("usage", {})
        self.method = u.get("method", "walk")
        self.quota_cmd = u.get("quota_cmd", "")
        self.cache_s = float(u.get("cache_seconds", 120))
        self.caps = {k.strip("/"): parse_size(v) for k, v in cfg.get("caps", {}).items()}
        self._cache: Usage | None = None

    @classmethod
    def from_config(cls, path: str = "configs/storage.toml", root: str | None = None):
        with open(path, "rb") as f:
            return cls(tomllib.load(f), root=root or os.environ.get("PROJECT_ROOT"))

    # ------------------------------------------------------------ measuring
    def _walk(self) -> Usage:
        total_b, total_i = 0, 0
        per = {cap: [0, 0] for cap in self.caps}
        cap_keys = sorted(self.caps, key=len, reverse=True)   # longest prefix wins
        stack = [self.root]
        while stack:
            d = stack.pop()
            try:
                it = os.scandir(d)
            except OSError:
                continue
            with it:
                for e in it:
                    try:
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    # allocated size can exceed apparent size on parallel filesystems
                    size = max(st.st_size, getattr(st, "st_blocks", 0) * 512)
                    total_b += size
                    total_i += 1
                    rel = os.path.relpath(e.path, self.root).replace(os.sep, "/")
                    for cap in cap_keys:
                        if rel == cap or rel.startswith(cap + "/"):
                            per[cap][0] += size
                            per[cap][1] += 1
                            break
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
        return Usage(total_b, total_i, per)

    def _cmd(self) -> Usage:
        out = subprocess.run(shlex.split(self.quota_cmd), capture_output=True, text=True,
                             timeout=120, check=True).stdout.split()
        walked = self._walk() if self.caps else Usage(0, 0)   # caps still need per-folder numbers
        return Usage(float(out[0]), int(out[1]), walked.per_folder)

    def usage(self, fresh: bool = False) -> Usage:
        if not fresh and self._cache and time.time() - self._cache.measured_at < self.cache_s:
            return self._cache
        u = self._cmd() if self.method == "cmd" and self.quota_cmd else self._walk()
        try:
            st = os.statvfs(self.root)
            u.fs_free_bytes = st.f_bavail * st.f_frsize
        except OSError:
            pass
        u.measured_at = time.time()
        self._cache = u
        return u

    def note_written(self, nbytes: float, ninodes: int = 1, folder: str | None = None):
        """Update the cached measurement after a write, so back-to-back ensure() calls
        within cache_seconds still see the new data."""
        if self._cache:
            self._cache.bytes += nbytes
            self._cache.inodes += ninodes
            self._cache.fs_free_bytes -= nbytes
            if folder and folder.strip("/") in self._cache.per_folder:
                self._cache.per_folder[folder.strip("/")][0] += nbytes
                self._cache.per_folder[folder.strip("/")][1] += ninodes

    # ------------------------------------------------------------ checking
    def problems(self, need_bytes: float = 0, need_inodes: int = 0,
                 folder: str | None = None, fresh: bool = False) -> list[str]:
        u = self.usage(fresh=fresh)
        out = []
        if u.bytes + need_bytes > self.stop * self.budget_bytes:
            out.append(f"bytes: {human(u.bytes)} + {human(need_bytes)} > "
                       f"{self.stop:.0%} of {human(self.budget_bytes)}")
        if u.inodes + need_inodes > self.stop * self.budget_inodes:
            out.append(f"inodes: {u.inodes:,} + {need_inodes:,} > "
                       f"{self.stop:.0%} of {self.budget_inodes:,}")
        if u.fs_free_bytes - need_bytes < self.min_free_fs:
            out.append(f"filesystem free space {human(u.fs_free_bytes)} - {human(need_bytes)} "
                       f"< floor {human(self.min_free_fs)}")
        if folder is not None:
            f = folder.strip("/")
            if f in self.caps:
                used = u.per_folder.get(f, [0, 0])[0]
                if used + need_bytes > self.caps[f]:
                    out.append(f"folder {f}: {human(used)} + {human(need_bytes)} > cap {human(self.caps[f])}")
            else:
                out.append(f"folder {f!r} has no cap in configs/storage.toml; add one before writing there")
        return out

    def ensure(self, need_bytes: float = 0, need_inodes: int = 0, folder: str | None = None):
        p = self.problems(need_bytes, need_inodes, folder)
        if p:
            p = self.problems(need_bytes, need_inodes, folder, fresh=True)   # re-measure before refusing
        if p:
            raise StorageBudgetExceeded("; ".join(p))

    def wait_until_ok(self, need_bytes: float = 0, need_inodes: int = 0, folder: str | None = None,
                      poll_s: float = 600, max_wait_s: float | None = None, log=print):
        """Block until the write fits (e.g. while another job cleans up). Raise after max_wait_s."""
        t0 = time.time()
        while True:
            try:
                self.ensure(need_bytes, need_inodes, folder)
                return
            except StorageBudgetExceeded as e:
                if max_wait_s is not None and time.time() - t0 > max_wait_s:
                    raise
                log(f"[storage_guard] paused: {e}; retrying in {poll_s:.0f}s")
                time.sleep(poll_s)

    def level(self) -> str:
        u = self.usage()
        frac = max(u.bytes / self.budget_bytes, u.inodes / self.budget_inodes)
        over_cap = any(u.per_folder.get(f, [0, 0])[0] > cap for f, cap in self.caps.items())
        if frac > self.stop or over_cap or u.fs_free_bytes < self.min_free_fs:
            return "STOP"
        return "WARN" if frac > self.warn else "OK"

    def report(self) -> str:
        u = self.usage(fresh=True)
        lines = [f"project root: {self.root}",
                 f"status: {self.level()}",
                 f"bytes : {human(u.bytes):>10} of {human(self.budget_bytes)} ({u.bytes / self.budget_bytes:.1%})",
                 f"inodes: {u.inodes:>10,} of {self.budget_inodes:,} ({u.inodes / self.budget_inodes:.1%})",
                 f"filesystem free: {human(u.fs_free_bytes)}",
                 "", f"{'folder':<20} {'used':>10} {'cap':>10} {'files':>10}"]
        for f, cap in sorted(self.caps.items()):
            b, i = u.per_folder.get(f, [0, 0])
            flag = "  <-- over cap" if b > cap else ""
            lines.append(f"{f:<20} {human(b):>10} {human(cap):>10} {i:>10,}{flag}")
        return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/storage.toml")
    p.add_argument("--root", default=None, help="override [project].root (or set PROJECT_ROOT)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--need", default="0")
    c.add_argument("--inodes", type=int, default=0)
    c.add_argument("--folder", default=None)
    w = sub.add_parser("watch")
    w.add_argument("--every", type=float, default=900)
    w.add_argument("--log", default="logs/storage/usage.log")
    w.add_argument("--once", action="store_true")
    a = p.parse_args(argv)
    g = Guard.from_config(a.config, root=a.root)

    if a.cmd == "status":
        print(g.report())
        return 1 if g.level() == "STOP" else 0
    if a.cmd == "check":
        probs = g.problems(parse_size(a.need), a.inodes, a.folder, fresh=True)
        print("OK" if not probs else "REFUSED: " + "; ".join(probs))
        return 0 if not probs else 1
    if a.cmd == "watch":
        os.makedirs(os.path.dirname(os.path.join(g.root, a.log)) or ".", exist_ok=True)
        path = a.log if os.path.isabs(a.log) else os.path.join(g.root, a.log)
        while True:
            u = g.usage(fresh=True)
            rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "level": g.level(),
                   "bytes": u.bytes, "inodes": u.inodes, "fs_free": u.fs_free_bytes,
                   "per_folder": u.per_folder}
            with open(path, "a") as f:          # one append-only file, one inode
                f.write(json.dumps(rec) + "\n")
            print(f"[{rec['ts']}] {rec['level']} {human(u.bytes)} {u.inodes:,} inodes")
            if a.once:
                return 1 if rec["level"] == "STOP" else 0
            time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())

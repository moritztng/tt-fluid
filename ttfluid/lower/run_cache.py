"""Lowered programs kept between runs: a `ttfluid run` of a case it lowered before starts from the device images.

    entry = RunCache("~/.cache/tt-fluid").entry(case, runner_flags)
    entry.hit        # images of this exact lowering are on disk: run with --from-images entry.path
    entry.store()    # after a lowering wrote its images to entry.tmp: keep them (and drop the oldest entries)

The key is everything the images are lowered from: every runner flag except the run's own (iteration count, case path,
result file, write directory), the content of the case directory, every source file of tt-fluid, the CFD_ environment
variables, and the numpy and Python versions. A changed mesh, dictionary, field or flag is a new entry, never a stale
hit. The iteration count stays out of it because images run any count (lower/image_dev.py set_outer). The hash seed
stays out too: a lowering's images do not depend on it (tests/test_wave35_perf.py lowers under two seeds), and if they
did, a cached image would still be one of the lowerings a fresh run could produce.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from ttfluid.lower.cache import tree_digest

FORMAT = 1
# flags of the run, not the lowering (--cases / --legs / --overlap: how many cases or legs one process runs from the images)
RUN_ONLY = {"--out": 1, "--write": 1, "--case": 1, "--runs": 1, "--noemu": 0, "--emu-rows": 1, "--cases": 1, "--legs": 1,
            "--overlap": 1}


def lowering_flags(flags):
    """The runner flags without the run's own: the iteration count (second positional) and RUN_ONLY."""
    out, i = [], 0
    while i < len(flags):
        f = flags[i]
        if f in RUN_ONLY:
            i += 1 + RUN_ONLY[f]
            continue
        out.append(f)
        i += 1
    return [out[0]] + out[2:] if len(out) > 1 and not out[1].startswith("--") else out


def source_digest():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.blake2b(digest_size=16)
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def key(case, flags):
    env = {k: v for k, v in os.environ.items() if k.startswith(("CFD_", "WM_PROJECT"))}
    k = [FORMAT, lowering_flags([str(f) for f in flags]), tree_digest(case), source_digest(), env, np.__version__, sys.version.split()[0]]
    return hashlib.blake2b(json.dumps(k, sort_keys=True).encode(), digest_size=12).hexdigest()


class Entry:
    def __init__(self, root, k, keep_gb):
        self.root, self.keep_gb = root, keep_gb
        self.path = root / f"images-{k}"
        self.tmp = root / f".images-{k}.{os.getpid()}"
        self.hit = (self.path / "digests.json").is_file()
        if self.hit:
            os.utime(self.path)   # last use, for prune

    def store(self):
        """Keep the images a lowering wrote to tmp. False when there are none (the lowering refused or failed)."""
        if not (self.tmp / "digests.json").is_file():
            shutil.rmtree(self.tmp, ignore_errors=True)
            return False
        try:
            os.rename(self.tmp, self.path)
        except OSError:   # another run stored the same entry first
            shutil.rmtree(self.tmp, ignore_errors=True)
        prune(self.root, self.keep_gb, keep=self.path)
        return (self.path / "digests.json").is_file()

    def discard(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _bytes(d):
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def prune(root, keep_gb, keep=None):
    """Drop the least recently used entries until the cache holds at most keep_gb (never `keep`)."""
    entries = sorted((d for d in root.glob("images-*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    total = 0
    for d in entries:
        total += _bytes(d)
        if total > keep_gb * 1e9 and d != keep:
            shutil.rmtree(d, ignore_errors=True)


class RunCache:
    def __init__(self, root, keep_gb=20):
        self.root, self.keep_gb = Path(root).expanduser(), keep_gb
        self.root.mkdir(parents=True, exist_ok=True)

    def entry(self, case, flags):
        return Entry(self.root, key(case, flags), self.keep_gb)

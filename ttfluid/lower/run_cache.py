"""Lowered programs kept between runs: a `ttfluid run` of a case it lowered before starts from the device images.

    entry = RunCache("~/.cache/tt-fluid").entry(case, runner_flags)
    entry.hit        # images of this exact lowering are on disk: run with --from-images entry.path
    entry.store()    # after a lowering wrote its images to entry.tmp: keep them (and drop the oldest entries)

An entry is pinned while a process uses it: the Entry that hit or stored it, and a run_mesh --from-images reading it,
hold a shared lock on its digests.json, and prune never drops a locked entry. Without that, a sweep that lowers the
next case while the chips run this one, or a second board lowering its own case, deleted images a live run still reads.

The key is everything the images are lowered from: every runner flag except the run's own (iteration count, case path,
result file, write directory), the content of the case directory apart from its start values (lower/start.py
split_digest: the values in 0/ and a steady run's length), every source file of tt-fluid, the CFD_ environment
variables, and the numpy and Python versions. A changed mesh, dictionary, boundary type or flag is a new entry, never a
stale hit. A case that differs from the entry's only in its start values runs from the entry's images with its own
start state (run_mesh --state-in), built in seconds from the cached mesh: an inlet speed sweep lowers once. That
happens only when the entry was checked to carry exactly its own case's start state and the new values start the same
registers at zero (start.json, lower/start.py); otherwise the case gets an entry of its own, keyed with its values. The iteration count stays out of it because images run any count (lower/image_dev.py set_outer). The hash seed
stays out too: a lowering's images do not depend on it (tests/test_wave35_perf.py lowers under two seeds), and if they
did, a cached image would still be one of the lowerings a fresh run could produce.
"""
import fcntl
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


FORMAT = 2   # 2: keyed without the start values (lower/start.py)
# flags of the run, not the lowering (--cases / --legs / --overlap: how many cases or legs one process runs from the images)
RUN_ONLY = {"--out": 1, "--write": 1, "--case": 1, "--runs": 1, "--noemu": 0, "--emu-rows": 1, "--cases": 1, "--legs": 1,
            "--overlap": 1, "--mesh-cache": 1, "--cache-keep-gb": 1, "--state-in": 1, "--stages": 1}   # --state-in: read only by a run from images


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


def key(case, flags, free=None):
    """The entry's key; `free`: the case's split_digest()[0] when the caller has it."""
    from ttfluid.lower import start
    env = {k: v for k, v in os.environ.items() if k.startswith(("CFD_", "WM_PROJECT"))}
    free = free or start.split_digest(case)[0]
    k = [FORMAT, lowering_flags([str(f) for f in flags]), free, source_digest(), env, np.__version__, sys.version.split()[0]]
    return hashlib.blake2b(json.dumps(k, sort_keys=True).encode(), digest_size=12).hexdigest()


def pin(d):
    """A shared lock on entry d's digests.json that keeps prune off it while the returned file is open. None: d is gone."""
    d = Path(d)
    try:
        f = open(d / "digests.json", "rb")
    except FileNotFoundError:
        return None
    fcntl.flock(f, fcntl.LOCK_SH)
    if (d / "digests.json").exists():   # not removed by a prune that held the lock while we waited for it
        return f
    f.close()
    return None


def _drop(d):
    """Remove entry d unless a process has it pinned. True when it is gone."""
    try:
        f = open(d / "digests.json", "rb")
    except FileNotFoundError:   # never a whole entry (store renames only complete ones in)
        shutil.rmtree(d, ignore_errors=True)
        return True
    with f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        shutil.rmtree(d, ignore_errors=True)
        return True


class Entry:
    def __init__(self, root, k, keep_gb, values=None):
        self.root, self.keep_gb = root, keep_gb
        self.path = root / f"images-{k}"
        self.tmp = root / f".images-{k}.{os.getpid()}"
        self._pin = pin(self.path)
        self.hit = self._pin is not None
        self.state = None   # the start state to run the images from, when they were lowered from other start values
        self._values = values
        if self.hit:
            os.utime(self.path)   # last use, for prune

    def start(self):
        try:
            return json.loads((self.path / "start.json").read_text())
        except (OSError, ValueError):
            return None

    def record(self, case, mesh_root):
        """start.json for the images just stored (lower/start.py record). Without it the entry serves only its own values."""
        from ttfluid.lower import start
        try:
            return start.record(self.path, case, mesh_root, values=self._values)
        except Exception as exc:   # the entry stays usable for its own case and no other
            print("lowering cache: start state not checked (%s: %s)" % (type(exc).__name__, exc), flush=True)
            rec = dict(values=start.split_digest(case)[1] if self._values is None else self._values, state_ok=False)
            (self.path / "start.json").write_text(json.dumps(rec))
            return rec

    def run_flags(self):
        out = ["--from-images", str(self.path)]
        return out + ["--state-in", str(self.state)] if self.state else out

    def store(self):
        """Keep the images a lowering wrote to tmp. False when there are none (the lowering refused or failed)."""
        if not (self.tmp / "digests.json").is_file():
            shutil.rmtree(self.tmp, ignore_errors=True)
            return False
        try:
            os.rename(self.tmp, self.path)
        except OSError:   # another run stored the same entry first
            shutil.rmtree(self.tmp, ignore_errors=True)
        self._pin = pin(self.path)
        prune(self.root, self.keep_gb, keep=self.path)
        return self._pin is not None

    def discard(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _bytes(d):
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def prune(root, keep_gb, keep=None):
    """Drop the least recently used entries until the cache holds at most keep_gb (never `keep`, never a pinned one)."""
    entries = sorted((d for d in root.glob("images-*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    total = 0
    for d in entries:
        n = _bytes(d)
        if total + n <= keep_gb * 1e9 or d == keep or not _drop(d):
            total += n


class RunCache:
    def __init__(self, root, keep_gb=20):
        self.root, self.keep_gb = Path(root).expanduser(), keep_gb
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def meshes(self):
        return self.root / "mesh"

    def entry(self, case, flags):
        """The entry to run `case` from: one lowered from this case's start values, or from other values on the same
        mesh, dictionaries and boundary types with entry.state set; or a miss to lower into."""
        from ttfluid.lower import start
        free, values = start.split_digest(case)
        k = key(case, flags, free)
        e = Entry(self.root, k, self.keep_gb, values=values)
        if not e.hit:
            return e
        rec = e.start()
        if rec is not None and rec["values"] == values:
            return e
        if rec is not None and rec["state_ok"] and start.steady(case):
            out = self.root / (".state-%s-%s.%d.npz" % (k, values[:8], os.getpid()))
            try:
                st = start.start_state(e.path, case, self.meshes, out)
            except Exception as exc:
                st = None
                print("lowering cache: no start state for %s (%s: %s)" % (case, type(exc).__name__, exc), file=sys.stderr, flush=True)
            if st is not None and "--state-in" in flags:   # the run's own start state replaces the images' anyway
                os.unlink(st)
                return e
            if st is not None:
                e.state = st
                return e
        return Entry(self.root, "%s-%s" % (k, values[:8]), self.keep_gb)   # lowered from these values themselves

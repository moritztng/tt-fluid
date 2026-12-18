"""Staged cache of a lowering: a stage whose inputs did not change is read back instead of rebuilt.

    cache = Cache("~/flx/cache")
    mesh, prog = cache.get("trace", inputs, build)     # build() runs only when no entry has these inputs

A stage is keyed by a digest of everything it reads: its flags, the content of its input files, the source of the
modules it runs, the interpreter's hash seed and the numpy version. The entry is the pickled value with every numpy
array out of band in one flat file, which a hit maps into memory copy-on-write: no read, no second copy, and the pages
are the kernel's to evict. An image lowered through the cache is byte-equal to one lowered without it
(tests/test_lower_cache.py; the same test turns red when a key leaves out one of its inputs).

Entries are directories <root>/<stage>-<key>/ with value.pkl, buffers.bin and inputs.json (what the key was made of,
so two entries of one stage can be diffed). A build is written beside the cache and renamed in, so a killed lowering
leaves no half entry and two lowerings that miss at once both succeed. With keep_gb the cache is held under that size:
after a store the least recently used entries are dropped (prune), never one this lowering used or a process has mapped.
"""
import hashlib
import json
import mmap
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = 1   # bump when the entry layout changes: older entries are then never hit
SKIP = ("postProcessing", "dynamicCode")   # case sub-directories no solver input lives in


_STAT_MIN_BYTES = 1 << 20   # only cache digests of files >= 1 MB (polyMesh files, not tiny dicts)
_STAT_AGE_NS = 2_000_000_000   # require mtime >= 2 s in the past so rapid edits never hit stale metadata
_STAT_MEM = {}


def _stat_cache_path():
    root = Path(os.environ.get("TTFLUID_CACHE", "~/.cache/tt-fluid")).expanduser()
    return root / ".file_digests.json"


def _load_stat_cache():
    p = _stat_cache_path()
    try:
        return json.loads(p.read_text()) if p.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_stat_cache(data):
    p = _stat_cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        if len(data) > 4096:
            data = dict(list(data.items())[-2048:])
        tmp = p.with_name(f".file_digests.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, p)
    except OSError:
        pass


def _file_digest(p, stat_cache=None, dirty=None):
    st = None
    key = None
    standalone = stat_cache is None
    try:
        rp = os.path.realpath(p)
        st = os.stat(rp)
        if st.st_size >= _STAT_MIN_BYTES and time.time_ns() - st.st_mtime_ns >= _STAT_AGE_NS:
            key = f"{rp}|{st.st_dev}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}"
            hit = _STAT_MEM.get(key) if standalone else stat_cache.get(key)
            if hit is not None:
                return hit
            if standalone:
                sc = _load_stat_cache()
                hit = sc.get(key)
                if hit is not None:
                    _STAT_MEM[key] = hit
                    return hit
                stat_cache = sc
    except OSError:
        pass
    h = hashlib.blake2b(digest_size=16)
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    d = h.hexdigest()
    if key is not None:
        _STAT_MEM[key] = d
        if dirty is not None:
            dirty[key] = d
        elif standalone and stat_cache is not None:
            stat_cache[key] = d
            _save_stat_cache(stat_cache)
    return d


def array_digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.blake2b(a.reshape(-1).view(np.uint8), digest_size=16, person=("%s%s" % (a.dtype.str, a.shape)).encode()[:16]).hexdigest() + str(a.shape)


def tree_digest(path):
    """Content digest of a file, or of every file under a directory (names and bytes; an OpenFOAM case)."""
    path = Path(path)
    if path.is_file():
        return _file_digest(path)
    files = sorted(p for p in path.rglob("*") if p.is_file() and not any(
        q in SKIP or q.startswith(("processor", "log")) for q in p.relative_to(path).parts))
    sc = _load_stat_cache()
    dirty = {}
    with ThreadPoolExecutor(8) as ex:
        dig = list(ex.map(lambda p: _file_digest(p, sc, dirty), files))
    if dirty:
        sc.update(dirty)
        _save_stat_cache(sc)
    return hashlib.blake2b(json.dumps([[str(p.relative_to(path)), d] for p, d in zip(files, dig)]).encode(), digest_size=16).hexdigest()


def source_digest(names):
    """Digest of the source files of these modules or packages (dotted names; a package means every .py in it)."""
    import importlib.util
    files = []
    for n in names:
        spec = importlib.util.find_spec(n)
        files += [f for d in spec.submodule_search_locations or () for f in Path(d).glob("*.py")] or [Path(spec.origin)]
    return hashlib.blake2b(b"".join(f.name.encode() + f.read_bytes() for f in sorted(set(files))), digest_size=16).hexdigest()


def process_inputs():
    """What every stage depends on besides its own inputs: iteration order of sets (the hash seed) and the arithmetic."""
    return dict(format=FORMAT, hashseed=os.environ.get("PYTHONHASHSEED", "random:%d" % os.getpid()), numpy=np.__version__,
                python=sys.version.split()[0])


def _view(root, offset, shape, strides, dtype):
    return np.ndarray(shape, dtype, buffer=root, offset=offset, strides=strides)


class _Pickler(pickle.Pickler):
    """A view is stored as its place in the array that owns the memory, so arrays that shared memory share it again
    after the load. The lowering relies on that: machine.cse matches gather index arrays by their address (_aid)."""

    def reducer_override(self, a):
        if type(a) is not np.ndarray or a.base is None or a.dtype.hasobject:
            return NotImplemented
        root = a
        while type(root.base) is np.ndarray:
            root = root.base
        if root.base is not None or not (root.flags.c_contiguous or root.flags.f_contiguous) or not root.flags.owndata:
            return NotImplemented
        off = a.__array_interface__["data"][0] - root.__array_interface__["data"][0]
        return _view, (root, off, a.shape, a.strides, a.dtype)


class Cache:
    def __init__(self, root, floor_gb=0, log=print, omit=(), keep_gb=0):
        """floor_gb: an entry that would leave the disk under this many GB free is not stored (the lowering goes on).
        keep_gb: after a store, least recently used entries are dropped until the cache holds at most this much (0: never).
        omit: input names left out of every key. Only for the test that proves the gate can fail."""
        self.root, self.floor, self.log, self.omit, self.keep = Path(root).expanduser(), floor_gb * 1e9, log, set(omit), keep_gb
        self.root.mkdir(parents=True, exist_ok=True)
        self._mmaps, self._used = [], set()

    def evict(self):
        """Advise the kernel to drop resident pages of every mmap'd cache buffer (data stays intact in buffers.bin)."""
        for mm in self._mmaps:
            if not mm.closed and len(mm):
                try:
                    mm.madvise(mmap.MADV_DONTNEED, 0, len(mm))
                except (OSError, ValueError):
                    pass

    def key(self, stage, inputs):
        inputs = {k: v for k, v in dict(inputs, **process_inputs()).items() if k not in self.omit}
        return hashlib.blake2b(json.dumps([stage, inputs], sort_keys=True, default=str).encode(), digest_size=10).hexdigest(), inputs

    def get(self, stage, inputs, build):
        key, inputs = self.key(stage, inputs)
        d = self.root / f"{stage}-{key}"
        t0 = time.time()
        try:
            os.utime(d)   # last use, for prune()
            value = self._load(d)
            self._used.add(d.name)
            self.log("cache: %s read from %s in %.1f s" % (stage, d, time.time() - t0), flush=True)
            return value
        except FileNotFoundError:   # no entry, or another lowering's prune took it during the read: build
            pass
        value = build()
        t1 = time.time()
        tmp = self.root / f".{stage}-{key}.{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            n = self._store(tmp, value, self.floor)
            if n is None:
                self.log("cache: %s not stored, the disk would fall under its floor" % stage, flush=True)
                shutil.rmtree(tmp)
                return value
            (tmp / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True, default=str))
            os.rename(tmp, d)
        except OSError:   # another lowering stored the same entry first (rename onto a full directory), or the disk is full
            shutil.rmtree(tmp, ignore_errors=True)
            if not (d / "value.pkl").exists():
                raise
        self.log("cache: %s built in %.1f s, stored to %s in %.1f s (%.2f GB)" % (stage, t1 - t0, d, time.time() - t1, n / 1e9), flush=True)
        self._used.add(d.name)
        if self.keep:
            self.prune(self.keep)
        return value

    def prune(self, keep_gb):
        """Drop least recently used entries (directory mtime, set by every hit) until the cache holds at most keep_gb.
        An entry a live process has mapped stays, and so does every entry this lowering read or stored. Returns the
        dropped names."""
        root, mapped = self.root.resolve(), set()
        for maps in Path("/proc").glob("[0-9]*/maps"):
            try:
                mapped.update(Path(w).parent for w in maps.read_text().split() if w.startswith(str(root)))
            except OSError:   # the process ended, or is another user's
                pass
        size = lambda d: sum(f.stat().st_blocks for f in d.iterdir()) * 512   # on disk: buffers.bin has holes
        entries = sorted(((d.stat().st_mtime, d, size(d)) for d in root.iterdir() if d.is_dir() and d.name[0] != "."), reverse=True)
        total, dropped = 0, []
        for _, d, n in entries:   # most recent first: an entry goes once the ones used after it fill the budget
            if total + n <= keep_gb * 1e9 or d.name in self._used or d in mapped:
                total += n
            else:
                shutil.rmtree(d, ignore_errors=True)
                dropped.append(d.name)
        if dropped:
            self.log("cache: pruned %d entries to %.2f GB: %s" % (len(dropped), total / 1e9, " ".join(dropped)), flush=True)
        return dropped

    @staticmethod
    def _store(d, value, floor=0):
        """value.pkl + buffers.bin: every out-of-band buffer at a 4-KB boundary (zero 4-KB blocks left as holes),
        its offset and length in the index. Returns the stored bytes, or None when they would leave the disk under
        `floor` bytes free."""
        bufs = []
        with open(d / "value.pkl", "wb") as f:
            _Pickler(f, protocol=5, buffer_callback=bufs.append).dump(value)
        raws = [b.raw() for b in bufs]
        from .. import _native
        has_native = _native.get_lib() is not None
        used_list, need = [], 0
        for m in raws:
            if m.nbytes:
                a = np.frombuffer(m, np.uint8)
                u = _native.used_pages_4k(a) if has_native else None
                if u is None:
                    n = len(a) // 4096
                    head = a[:n * 4096].view(np.uint64).reshape(n, 512).any(1) if n else np.zeros(0, bool)
                    u = np.r_[head, a[n * 4096:].any()] if len(a) > n * 4096 else head
                used_list.append(u)
                need += int(u.sum()) * 4096
            else:
                used_list.append(None)
        if shutil.disk_usage(d).free - need < floor:
            return None
        index, off = [], 0
        tasks = []
        chunk = 1 << 26   # 64 MB chunks for parallel pwrite
        for m, u in zip(raws, used_list):
            if u is not None:
                a = memoryview(m).cast("B")
                edge = np.flatnonzero(np.diff(np.r_[False, u, False]))
                for lo, hi in zip(edge[::2].tolist(), edge[1::2].tolist()):
                    b0 = lo * 4096
                    b1 = min(hi * 4096, len(a))
                    for pos in range(b0, b1, chunk):
                        end = min(pos + chunk, b1)
                        tasks.append((a[pos:end], off + pos))
            index.append((off, m.nbytes))
            off = -(-(off + max(m.nbytes, 1)) // 4096) * 4096   # an empty array keeps an address of its own
        with open(d / "buffers.bin", "wb", buffering=0) as f:
            fd = f.fileno()
            os.ftruncate(fd, off)
            def _write_one(it):
                mv, foff = it
                p, n = 0, len(mv)
                while p < n:
                    w = os.pwrite(fd, mv[p:], foff + p)
                    assert w > 0
                    p += w
            if len(tasks) > 1:
                with ThreadPoolExecutor(min(8, len(tasks))) as ex:
                    list(ex.map(_write_one, tasks))
            elif tasks:
                _write_one(tasks[0])
        (d / "index.json").write_text(json.dumps(index))
        return need

    def _load(self, d):
        index = json.loads((d / "index.json").read_text())
        with open(d / "buffers.bin", "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if index and index[-1][0] + index[-1][1] else None
        if mm is not None:
            self._mmaps.append(mm)
        view = memoryview(mm) if mm is not None else memoryview(b"")
        with open(d / "value.pkl", "rb") as f:
            return pickle.load(f, buffers=[view[o:o + n] for o, n in index])


class Sizes:
    """What a lowering line came to, kept beside the stages: CB bytes a core, the image's bytes on disk, peak resident
    GB. A line that was lowered (or run with --preflight) once is refused in its first seconds from then on when it
    cannot end well: CB bytes over --l1-bytes, the image against the disk floor, the peak against the memory the host
    has. `line` keys the exact line, `trace` the case and the cores: a new line of a known case still has a peak."""

    def __init__(self, cache, line, trace):
        self.f = cache.root / ("sizes-%s.json" % cache.key("sizes", line)[0])
        self.g = cache.root / ("peak-%s.json" % cache.key("peak", trace)[0])

    def known(self):
        rec = json.loads(self.f.read_text()) if self.f.exists() else {}
        if "peak_gb" not in rec and self.g.exists():
            rec["peak_gb"] = json.loads(self.g.read_text())["peak_gb"]
        return rec

    def note(self, **rec):
        for f, r in ((self.f, rec), (self.g, dict(peak_gb=rec["peak_gb"]))):   # the case's peak is its latest: a lowering that needs less lowers it
            tmp = f.with_suffix(".%d" % os.getpid())
            tmp.write_text(json.dumps(r))
            os.replace(tmp, f)


def mem_available_gb():
    with open("/proc/meminfo") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / (1 << 20)

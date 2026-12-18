"""Unit tests for outside-device overhead optimizations (wk/flx4-overhead)."""
import os
import shutil
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from ttfluid.lower import cache as lower_cache
from ttfluid.lower import image as img_mod
from ttfluid.lower import image_dev
from ttfluid.solver import foamio
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parent.parent


def test_crc32_combine_matches_zlib():
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size=100_037, dtype=np.uint8).tobytes()
    ref = zlib.crc32(data) & 0xFFFFFFFF
    for splits in ([0], [1], [7, 13, 64, 4096], [1000, 33333, 66667]):
        pts = [0] + splits + [len(data)]
        crc = 0
        for a, b in zip(pts, pts[1:]):
            part = data[a:b]
            crc = img_mod._crc32_combine(crc, zlib.crc32(part) & 0xFFFFFFFF, len(part))
        assert crc == ref


def test_save_state_parallel_chunked_zip_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    # Include an array > 32 MB to exercise parallel chunked CRC32 + pwrite.
    big = rng.standard_normal(5_000_000).astype(np.float64)  # 40 MB
    small = rng.standard_normal((128, 3)).astype(np.float64)
    out = tmp_path / "state_out.npz"
    hist = '[{"outer": 1, "U": 0.1}]'
    img_mod.save_state(out, {"big": big, "U": small}, hist_json=hist, ell_order="face")

    with zipfile.ZipFile(out, "r") as zf:
        assert zf.testzip() is None

    loaded = img_mod.load_state(out)
    assert np.array_equal(loaded["big"], big)
    assert np.array_equal(loaded["U"], small)
    assert str(loaded["ell_order"]) == "face"
    with np.load(out) as z:
        assert str(z["hist"]) == hist


def test_file_digest_stat_cache(tmp_path):
    p = tmp_path / "payload.bin"
    payload = b"A" * max(lower_cache._STAT_MIN_BYTES, 1 << 20)
    p.write_bytes(payload)
    # Fresh file (<2 s old) computes exact digest without caching stale entry.
    sc = {}
    dirty = {}
    d1 = lower_cache._file_digest(p, sc, dirty)
    assert d1 == lower_cache._file_digest(p)
    assert not dirty

    # Aged file (>2 s old) populates dirty dict and hits on repeat calls.
    old_t = time.time() - 60.0
    os.utime(p, (old_t, old_t))
    d2 = lower_cache._file_digest(p, sc, dirty)
    assert d2 == d1
    assert len(dirty) == 1
    sc.update(dirty)
    dirty.clear()
    d2_hit = lower_cache._file_digest(p, sc, dirty)
    assert d2_hit == d1
    assert not dirty

    # Overwriting with new content invalidates via size/mtime change.
    p.write_bytes(payload + b"tail")
    os.utime(p, (old_t + 10.0, old_t + 10.0))
    d3 = lower_cache._file_digest(p, sc, dirty)
    assert d3 != d1
    assert d3 == lower_cache._file_digest(p)


def test_mesh_boundary_only_and_fields_only_binary_write(tmp_path):
    src = ROOT / "cases/pitzDaily"
    full_dir = tmp_path / "full"
    fast_dir = tmp_path / "fast"
    shutil.copytree(src, full_dir)
    shutil.copytree(src, fast_dir)

    # Switch both controlDicts to writeFormat binary;
    for d in (full_dir, fast_dir):
        cd = d / "system/controlDict"
        cd.write_text(cd.read_text().replace("writeFormat     ascii;", "writeFormat     binary;"))

    # Full solver write (binary)
    s_full = SimpleFoam(full_dir)
    s_full.time = 5
    s_full.write(full_dir)

    # Fast fields_only + boundary_only writer (binary)
    s_fast = SimpleFoam(fast_dir, fields_only=True)
    s_fast.time = 5
    s_fast.write(fast_dir)

    for fname in ("U", "p", "k", "omega", "nut"):
        b_full = (full_dir / "5" / fname).read_bytes()
        b_fast = (fast_dir / "5" / fname).read_bytes()
        assert b"format      binary;" in b_fast[:1024]
        rf_fast = foamio.read_field(fast_dir / "5" / fname)
        assert np.all(np.isfinite(np.asarray(rf_fast["internal"])))
        if fname in ("U", "p", "k"):
            assert b_full == b_fast, f"binary mismatch on {fname}"

    # Default ASCII writeFormat still writes ASCII.
    ascii_dir = tmp_path / "ascii"
    shutil.copytree(src, ascii_dir)
    s_asc = SimpleFoam(ascii_dir, fields_only=True)
    s_asc.time = 6
    s_asc.write(ascii_dir)
    assert b"format      ascii;" in (ascii_dir / "6" / "U").read_bytes()[:1024]


def _make_synthetic_chips(tmp_path, K=2, P=4, HPG=8, CPG=12):
    """Build K minimal on-disk _Chip directories with page-sized rows (PAGE bytes = DEVBLK uint32s)."""
    DEVBLK = img_mod.PAGE // 4  # 1024 uint32s = 4096 bytes = 1 PAGE
    rng = np.random.default_rng(123)
    chips = []
    arrs = []
    for k in range(K):
        d = tmp_path / f"chip{k}"
        d.mkdir()
        arena = rng.integers(0, 1 << 31, size=(P, DEVBLK), dtype=np.uint32)
        home = rng.integers(0, 1 << 31, size=(P * HPG, DEVBLK), dtype=np.uint32)
        consts = rng.integers(0, 1 << 31, size=(P * CPG, DEVBLK), dtype=np.uint32)
        blob = rng.integers(0, 1 << 31, size=(P, DEVBLK * 2), dtype=np.uint32)
        a = {"arena": arena, "home": home, "consts": consts, "blob": blob}
        for nm, arr in a.items():
            np.save(d / f"{nm}.npy", arr)
        chips.append(img_mod._ChipFiles(d))
        arrs.append(a)
    home_mask = np.zeros((K, P * HPG), bool)
    const_mask = np.zeros((K, P * CPG), bool)
    home_mask[:, ::2] = True
    const_mask[:, 1::2] = True
    home_mask[1, 3] = True
    const_mask[0, 0] = True
    return chips, arrs, home_mask, const_mask, DEVBLK


def test_read_into_masked_skips_unneeded_pages(tmp_path):
    chips, arrs, home_mask, _, DEVBLK = _make_synthetic_chips(tmp_path)
    # Build row mapping placing masked pages into compact output slots, leaving unmasked as -1.
    row = np.full(home_mask.shape[1], -1, np.int64)
    kept = np.flatnonzero(home_mask[0])
    row[kept] = np.arange(len(kept))
    out = np.zeros((len(kept), DEVBLK), np.uint32)
    chips[0].read_into("home", out, row=row, masked=True)
    assert np.array_equal(out, arrs[0]["home"][kept])


@pytest.mark.skipif(sys.platform != "linux", reason="ForkPreloader requires Linux fork")
def test_fork_preloader_and_shm_ahead_roundtrip(tmp_path):
    """Run ForkPreloader in a clean single-threaded subprocess (matching run_mesh.py's active_count() == 1 guard)."""
    import subprocess
    K, P, HPG, CPG = 2, 4, 8, 12
    _make_synthetic_chips(tmp_path, K, P, HPG, CPG)
    script = f"""
import os, sys, threading
import numpy as np
from pathlib import Path
from ttfluid.lower import image as img_mod
from ttfluid.lower import image_dev

assert threading.active_count() == 1
tmp = Path({str(tmp_path)!r})
K, P, HPG, CPG = {K}, {P}, {HPG}, {CPG}
COLS = img_mod.PAGE // 4
DEVBLK = list(range(K))
W = 4
part_cap = 6 * img_mod.PAGE
chips = [img_mod._ChipFiles(tmp / f"chip{{k}}") for k in range(K)]
arrs = [{{nm: np.load(tmp / f"chip{{k}}/{{nm}}.npy") for nm in ("arena", "home", "consts", "blob")}} for k in range(K)]
home_mask = np.zeros((K, P * HPG), bool); home_mask[:, ::2] = True; home_mask[1, 3] = True
const_mask = np.zeros((K, P * CPG), bool); const_mask[:, 1::2] = True; const_mask[0, 0] = True

sg_consts = image_dev.Staged(DEVBLK, (P * CPG, COLS), lambda k, out, row: chips[k].read_into("consts", out, row=row, masked=True), lambda k: const_mask[k], cap=part_cap)
sg_home = image_dev.Staged(DEVBLK, (P * HPG, COLS), lambda k, out, row: chips[k].read_into("home", out, row=row, masked=True), lambda k: home_mask[k], cap=part_cap)
def _filled(name):
    return ((P, COLS), lambda k, out: chips[k].read_into("arena", out)) if name == "arena" else ((P, COLS * 2), lambda k, out: chips[k].read_into("blob", out))

pre = image_dev.ForkPreloader(K, DEVBLK, filled_fn=_filled, staged_map={{"consts": sg_consts, "home": sg_home}}, map_W=W)
child_pid = pre._pid
try:
    a_arr = pre.get_array("arena")
    for k in range(K):
        assert np.array_equal(a_arr[k * P:(k + 1) * P], arrs[k]["arena"])
    pre._close_shm("arena")

    for name, sg in (("consts", sg_consts), ("home", sg_home)):
        ah = pre.ahead(name)
        placed, _full, _shape, parts, _works = ah.meta()
        assert placed
        if name == "consts":
            assert len(parts) >= 2
        ref_pieces = sg.pieces()
        assert len(parts) == len(ref_pieces)
        for rp in ref_pieces:
            piece = ah.next()
            ref = image_dev.host_buffer(K, DEVBLK, rp.shape, rp.fill)
            assert np.array_equal(piece, ref)
            ah.done()

    b_arr = pre.get_array("blob")
    for k in range(K):
        assert np.array_equal(b_arr[k * P:(k + 1) * P], arrs[k]["blob"])
    pre._close_shm("blob")
    pre.detach_stop()
finally:
    pre.close()
try:
    os.waitpid(child_pid, os.WNOHANG)
    raise AssertionError("child was not reaped")
except ChildProcessError:
    pass
print("FORK_PRELOADER_OK")
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, f"stderr:\n{r.stderr}\nstdout:\n{r.stdout}"
    assert "FORK_PRELOADER_OK" in r.stdout

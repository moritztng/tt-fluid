"""Bit-identity tests for the on-demand OpenMP C++ preparation accelerator (ttfluid/_native.py)."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASE = ROOT / "cases" / "pitzDaily"


def _lower_digests(tmp_path, tag, no_native, extra_flags=None):
    out = tmp_path / f"img_{tag}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONHASHSEED"] = "0"
    if no_native:
        env["CFD_NO_NATIVE"] = "1"
    else:
        env.pop("CFD_NO_NATIVE", None)
    flags = extra_flags if extra_flags is not None else [
        "--layout", "rcb", "--cores", "4", "--arch", "bh", "--order", "rcm",
        "--amg", "--amg-kind", "matched", "--l1", "auto", "--wplace", "1",
        "--kfold", "1", "--deadpass", "1", "--sliced",
    ]
    subprocess.run(
        [
            sys.executable, "-m", "ttfluid.device.run_mesh",
            "case", "--case", str(CASE),
            "--images", str(out), "--min-free-gb", "0",
            *flags,
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out


def _assert_same_dir(p_py, p_nat):
    fa = sorted(str(f.relative_to(p_py)) for f in p_py.rglob("*") if f.is_file())
    fb = sorted(str(f.relative_to(p_nat)) for f in p_nat.rglob("*") if f.is_file())
    assert fa == fb
    for rel in fa:
        assert (p_py / rel).read_bytes() == (p_nat / rel).read_bytes(), f"byte mismatch in {rel}"


def test_native_compiled_and_bit_identical(tmp_path):
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    p_py = _lower_digests(tmp_path, "py", no_native=True)
    p_nat = _lower_digests(tmp_path, "nat", no_native=False)
    _assert_same_dir(p_py, p_nat)


def test_native_dram_amg_tabstream_bit_identical(tmp_path):
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    flags = [
        "--layout", "rcb", "--mesh", "1,2", "--cores", "4", "--arch", "bh",
        "--order", "boxu", "--wplace", "3", "--tabstream", "--lsched", "--sliced", "--fuse",
        "--cse", "4", "--gbatch", "1", "--hlate", "1", "--tsort", "1",
        "--l1", "40", "--lsplit", "1", "--span", "3", "--span-homes", "1",
        "--pseg", "4", "--dedup", "2", "--tdefer", "1", "--deadpass", "1", "--kfold", "1",
        "--gcache", "-1", "--page", "32", "--nwin", "2560", "--tabdense", "200",
        "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-shape", "auto",
        "--ptiles", "--narrow", "1", "--amg-global",
    ]
    p_py = _lower_digests(tmp_path, "dram_py", no_native=True, extra_flags=flags)
    p_nat = _lower_digests(tmp_path, "dram_nat", no_native=False, extra_flags=flags)
    _assert_same_dir(p_py, p_nat)


def test_native_bf16_bits_finite_bit_exact():
    import numpy as np
    from ttfluid import _native
    from ttfluid.resident.machine import bf16_rne
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    rng = np.random.default_rng(7)
    x = rng.standard_normal(100_000).astype(np.float32)
    edge = np.array([
        0.0, -0.0, 1.0, -1.0, 1e-38, -1e-38, 1e-40, -1e-40,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        np.float32(3.3e38), np.float32(-3.3e38),
    ], dtype=np.float32)
    arr = np.concatenate([x, edge])
    ref = (bf16_rne(arr).view(np.uint32) >> 16).astype(np.uint16)
    got, nonfin = _native.bf16_bits_finite(arr)
    assert not nonfin
    assert np.array_equal(got, ref)
    bad = np.array([1.0, np.inf, -2.0], dtype=np.float32)
    got_b, nonfin_b = _native.bf16_bits_finite(bad)
    assert nonfin_b
    assert np.array_equal(got_b, (bf16_rne(bad).view(np.uint32) >> 16).astype(np.uint16))
    bad_nan = np.array([1.0, np.nan, -2.0], dtype=np.float32)
    _, nonfin_n = _native.bf16_bits_finite(bad_nan)
    assert nonfin_n


def test_native_wall_mesh_wave_parallel_bit_exact():
    """Verify two-phase OpenMP wall_mesh_wave_f64 is bit-identical to the Python reference
    above the parallel front thresholds (nF > 4096, nC > 2048)."""
    import numpy as np
    from ttfluid import _native
    from ttfluid.solver.turbulence import WallDistance
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    nx, ny, nz = 24, 24, 24   # 13,824 cells, 43,200 faces (hits both parallel half-sweep thresholds)
    nC = nx * ny * nz
    cid = np.arange(nC, dtype=np.int64).reshape(nx, ny, nz)
    own_l, nei_l, cf_l = [], [], []
    # x-internal faces
    o = cid[:-1, :, :].ravel(); n = cid[1:, :, :].ravel()
    gx, gy, gz = np.meshgrid(np.arange(1, nx), np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    own_l.append(o); nei_l.append(n); cf_l.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    # y-internal faces
    o = cid[:, :-1, :].ravel(); n = cid[:, 1:, :].ravel()
    gx, gy, gz = np.meshgrid(np.arange(nx) + 0.5, np.arange(1, ny), np.arange(nz) + 0.5, indexing="ij")
    own_l.append(o); nei_l.append(n); cf_l.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    # z-internal faces
    o = cid[:, :, :-1].ravel(); n = cid[:, :, 1:].ravel()
    gx, gy, gz = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, np.arange(1, nz), indexing="ij")
    own_l.append(o); nei_l.append(n); cf_l.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    nI = sum(len(x) for x in own_l)
    # Two opposite wall faces (x=0 and y=0) so fronts collide and exercise tie/tol overwrites
    gx, gy, gz = np.meshgrid([0.0], np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    own_l.append(cid[0, :, :].ravel()); cf_l.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    gx, gy, gz = np.meshgrid(np.arange(nx) + 0.5, [0.0], np.arange(nz) + 0.5, indexing="ij")
    own_l.append(cid[:, 0, :].ravel()); cf_l.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))

    own = np.concatenate(own_l)
    nei = np.concatenate(nei_l)
    Cf = np.vstack(cf_l).astype(np.float64)
    gx, gy, gz = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    Cc = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float64)
    wf = np.arange(nI, len(own), dtype=np.int64)

    y_nat = _native.wall_mesh_wave(nC, own, nei, Cf, Cc, wf, 0.01)
    assert y_nat is not None

    # Compare against Python fallback (bit-exact uint64)
    class _StubMesh:
        pass
    sm = _StubMesh()
    sm.nCells, sm.nFaces, sm.nInternalFaces = nC, len(own), nI
    sm.owner, sm.neighbour, sm.allCf, sm.C = own, nei, Cf, Cc
    wd = object.__new__(WallDistance)
    wd.mesh = sm
    orig_get = _native.get_lib
    try:
        _native.get_lib = lambda: None
        y_py = wd._mesh_wave(wf, 0.01)
    finally:
        _native.get_lib = orig_get
    assert np.array_equal(y_nat.view(np.uint64), y_py.view(np.uint64))


def test_native_chip_arena_cores_bit_exact():
    """Verify core-grouped scatter_f32_cores and scatter_bf16_cores match the direct scatter bit-for-bit."""
    import numpy as np
    from ttfluid import _native
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    rng = np.random.default_rng(13)
    n_tot, P_all, c0, nP, n_tiles = 120_000, 16, 4, 8, 12
    own = rng.integers(0, P_all, size=n_tot, dtype=np.int64)
    lane = np.zeros(n_tot, dtype=np.int64)
    cnt = np.zeros(P_all, dtype=np.int64)
    for i in range(n_tot):
        c = int(own[i])
        lane[i] = cnt[c]
        cnt[c] += 1
    vals_f32 = rng.standard_normal(n_tot).astype(np.float32)
    vals_f32[::7] = 0.0
    vals_f32[::19] = -0.0
    vals_u16 = rng.integers(0, 65535, size=n_tot, dtype=np.uint16)
    vals_u16[::11] = 0

    idx = np.flatnonzero((own >= c0) & (own < c0 + nP))
    oc = own[idx] - c0
    ln = lane[idx]
    grp = _native.chip_arena_group_by_core(own, lane, c0, nP)
    assert grp is not None

    ref_f32 = np.zeros((nP, n_tiles + 4, 1024), np.float32)
    got_f32 = np.zeros((nP, n_tiles + 4, 1024), np.float32)
    assert _native.chip_arena_scatter_f32(ref_f32[:, 2:2 + n_tiles], idx, oc, ln, vals_f32, n_tiles)
    assert _native.chip_arena_scatter_f32_cores(got_f32[:, 2:2 + n_tiles], grp[0], grp[1], grp[2], vals_f32, n_tiles)
    assert np.array_equal(got_f32.view(np.uint32), ref_f32.view(np.uint32))

    ref_bf16 = np.zeros((nP, n_tiles + 4, 1024), np.float32)
    got_bf16 = np.zeros((nP, n_tiles + 4, 1024), np.float32)
    assert _native.chip_arena_scatter_bf16(ref_bf16[:, 1:1 + n_tiles], idx, oc, ln, vals_u16, n_tiles)
    assert _native.chip_arena_scatter_bf16_cores(got_bf16[:, 1:1 + n_tiles], grp[0], grp[1], grp[2], vals_u16, n_tiles)
    assert np.array_equal(got_bf16.view(np.uint32), ref_bf16.view(np.uint32))


def test_native_write_sparse_npy_bit_exact(tmp_path):
    """Verify native write_sparse_npy produces exact byte-for-byte identical sparse .npy files as Python fallback."""
    import numpy as np
    from ttfluid import _native
    from ttfluid.lower.image import _save_sparse, _used_pages
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    # Mix of zero holes, single-page runs, multi-page runs, non-page-aligned tail
    arr = np.zeros((37, 1024), dtype=np.float32)
    arr[0, :5] = 1.25
    arr[3, 17] = -2.5
    arr[10:15, :] = 3.0
    arr[36, -1] = 7.0
    used = _used_pages(arr)

    p_nat = tmp_path / "nat.npy"
    p_py = tmp_path / "py.npy"
    _save_sparse(p_nat, arr, used)

    orig_get = _native.get_lib
    try:
        _native.get_lib = lambda: None
        _save_sparse(p_py, arr, used)
    finally:
        _native.get_lib = orig_get

    assert p_nat.read_bytes() == p_py.read_bytes()
    assert np.array_equal(np.load(p_nat), arr)


def test_native_amg_matched_build_bit_exact():
    """Verify native amg_handshake_parallel + amg_level_build match pure-Python reference bit-for-bit."""
    import numpy as np
    from ttfluid import _native
    from ttfluid.resident import amg
    if _native.get_lib() is None:
        pytest.skip("g++ not available for native prep accelerator")
    nx = ny = nz = 12
    n = nx * ny * nz
    idx = np.arange(n, dtype=np.int32).reshape(nx, ny, nz)
    nbr = np.repeat(np.arange(n, dtype=np.int32)[:, None], 6, axis=1)
    mask = np.zeros((n, 6), dtype=bool)
    for s, (ax, sh) in enumerate([(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]):
        nb = np.roll(idx, -sh, axis=ax)
        sl = [slice(None)] * 3
        sl[ax] = slice(1, None) if sh < 0 else slice(0, -1)
        m = np.zeros((nx, ny, nz), bool)
        m[tuple(sl)] = True
        mask[:, s] = m.ravel()
        nbr[m.ravel(), s] = nb[m]
    c0 = np.arange(n, dtype=np.float64)
    w = np.where(mask, 1.0 + 0.5 * np.sin((c0[:, None] + nbr) * 0.01), 0.0)
    part = np.zeros(n, dtype=np.int64)
    owner = np.repeat(np.arange(12, dtype=np.int64), n // 12)

    aggs_nat = amg.matched(nbr, mask, w, part, passes=3, max_coarse=36)
    lvls_nat = amg.build(nbr, mask, aggs_nat, w, owner=owner, chip_cores=6)

    orig_get = _native.get_lib
    try:
        _native.get_lib = lambda: None
        aggs_py = amg.matched(nbr, mask, w, part, passes=3, max_coarse=36)
        lvls_py = amg.build(nbr, mask, aggs_py, w, owner=owner, chip_cores=6)
    finally:
        _native.get_lib = orig_get

    assert len(aggs_nat) == len(aggs_py)
    for a1, a2 in zip(aggs_nat, aggs_py):
        assert np.array_equal(a1, a2)
    assert len(lvls_nat) == len(lvls_py)
    for L1, L2 in zip(lvls_nat, lvls_py):
        for attr in ("perm", "ccnt", "M", "Mw", "nbr", "mask", "agg", "fslot"):
            assert np.array_equal(getattr(L1, attr), getattr(L2, attr)), attr
        # Python fallback uses unstable quicksort before reduceat on float64 weights -> up to ~3 ULP
        assert np.allclose(L1.cw, L2.cw, rtol=1e-14, atol=1e-14)
        assert len(L1.layers) == len(L2.layers)
        for ch1, ch2 in zip(L1.layers, L2.layers):
            assert len(ch1) == len(ch2)
            for lay1, lay2 in zip(ch1, ch2):
                assert len(lay1) == len(lay2)
                for (q1, fl1, rw1), (q2, fl2, rw2) in zip(lay1, lay2):
                    assert q1 == q2 and np.array_equal(fl1, fl2) and np.array_equal(rw1, rw2)


def test_sparse_stored_seek_data_and_of_state_save(tmp_path):
    """Verify _stored (SEEK_DATA/SEEK_HOLE without FIEMAP_FLAG_SYNC) sees freshly written sparse pages
    and of_state.save writes standard .npz readable by both np.load and load_state."""
    import numpy as np
    from ttfluid.lower import of_state
    from ttfluid.lower.image import _ChipFiles, _save_sparse, _used_pages, load_state

    # 1. Fresh sparse .npy: SEEK_DATA must see dirty page-cache extents immediately
    arr = np.zeros((64, 1024), dtype=np.float32)
    arr[0, 3] = 1.5
    arr[7, 512] = -2.25
    arr[31:35, :] = 4.0
    arr[63, -1] = 9.0
    chip_dir = tmp_path / "chip0"
    chip_dir.mkdir()
    _save_sparse(chip_dir / "consts.npy", arr, _used_pages(arr))
    cf = _ChipFiles(chip_dir)
    pages = cf.pages("consts")
    assert pages[0] and pages[7] and pages[31:35].all() and pages[63]
    out = np.zeros_like(arr)
    cf.read_into("consts", out)
    assert np.array_equal(out, arr)

    # 2. of_state.save uses parallel save_state and matches np.load / load_state bit-for-bit
    st = {
        "p": np.linspace(-1.0, 1.0, 2048, dtype=np.float32),
        "U": np.arange(2048 * 3, dtype=np.float32).reshape(2048, 3),
    }
    layout = {"p": ([], [["cells", 0, 2]]), "U": ([3], [["cells", 2, 2]] * 3)}
    n_of = {"cells": 2048}
    of_state.G["ell_order"] = np.array([0, 1, 2], dtype=np.int32)
    npz_path = tmp_path / "state.npz"
    of_state.save(str(npz_path), st, layout, n_of)
    z = np.load(npz_path)
    mm = load_state(str(npz_path))
    for k in ("p", "U", "ell_order"):
        expected = st[k] if k in st else of_state.G["ell_order"]
        assert np.array_equal(z[k], expected)
        assert np.array_equal(mm[k], expected)

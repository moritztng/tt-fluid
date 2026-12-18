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

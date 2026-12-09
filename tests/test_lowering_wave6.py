"""Bit-exact regression tests for Gate G4 Wave 17b (lowering wave 6) CPU optimizations."""
from pathlib import Path

import numpy as np

from ttfluid.lower.image import Image
from ttfluid.resident import amg, deadpass, encode, machine
from ttfluid.resident.program import build
from ttfluid.solver.pimple import open_case

ROOT = Path(__file__).resolve().parents[1]
PITZ = ROOT / "cases" / "pitzDaily"


def _pitz_solver():
    return open_case(PITZ, backend="ell", dtype=np.float32, log=lambda *a: None)


def _pitz_machine(owner=None, workers=1, **kw):
    s = _pitz_solver()
    prog = build(s, 2, phase=True)
    opts = dict(
        P=16, layout="rcb", fuse=True, lsched=True, sliced=True,
        wplace=3, span=3, dedup=2, gbatch=1, lsplit=2, pseg=4,
        cse_ir=4, deadpass=True, kfold=True, owner=owner,
        workers=workers, log=lambda *a: None,
    )
    opts.update(kw)
    return machine.Machine(prog, s.mesh, **opts), prog, s


def test_amg_pure_numpy_csr_galerkin_matches_scipy():
    import scipy.sparse as sp

    rng = np.random.default_rng(7)
    n = 64
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(4.0)
        for j in (i - 1, i + 1, i - 8, i + 8):
            if 0 <= j < n:
                rows.append(i)
                cols.append(j)
                vals.append(-float(rng.uniform(0.2, 0.9)))
    A_sp = sp.csr_matrix((np.array(vals, np.float64), (rows, cols)), shape=(n, n))
    A_np = amg._CSR(A_sp.data.copy(), A_sp.indices.copy(), A_sp.indptr.copy(), A_sp.shape)
    agg = np.repeat(np.arange(n // 4, dtype=np.int32), 4)
    nc = int(agg.max()) + 1
    P_sp = sp.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, nc))
    Ac_ref = (P_sp.T @ A_sp @ P_sp).tocsr()
    Ac_ref.sum_duplicates()
    Ac_ref.sort_indices()
    Ac_fast = amg.csr_galerkin(A_np, agg, nc)
    assert Ac_fast.shape == Ac_ref.shape
    np.testing.assert_array_equal(Ac_fast.indptr, Ac_ref.indptr)
    np.testing.assert_array_equal(Ac_fast.indices, Ac_ref.indices)
    np.testing.assert_allclose(Ac_fast.data, Ac_ref.data, rtol=1e-12, atol=1e-12)


def test_left_mask_stable_exact_with_ties():
    rng = np.random.default_rng(123)
    for n in (1, 2, 17, 257, 4096):
        cd = rng.integers(-5, 6, size=n).astype(np.float64)
        for m in (0, 1, n // 3, n // 2, n - 1, n):
            got = machine._left_mask_stable(cd, m)
            ref = np.zeros(n, bool)
            ref[np.argsort(cd, kind="stable")[:m]] = True
            np.testing.assert_array_equal(got, ref)


def test_encode_runs_matches_reference():
    def _ref_runs(lanes, wide):
        w = lanes.astype(np.int64).copy()
        rs, rmax = (20, 4095) if wide else (16, 65535)
        if len(w):
            head = np.r_[True, np.diff(lanes) != 1]
            if wide:
                k = np.arange(len(w)) - np.maximum.accumulate(np.where(head, np.arange(len(w)), 0))
                head |= (k % rmax) == 0
            h = np.nonzero(head)[0]
            w[h] |= np.diff(np.r_[h, len(w)]) << rs
        return w.tolist()

    old_wide = encode.WIDE
    try:
        for wide in (False, True):
            encode.WIDE = wide
            cases = [
                np.array([], np.int32),
                np.array([7], np.int32),
                np.arange(10, 40, dtype=np.int32),
                np.array([0, 1, 2, 5, 6, 9, 10, 11, 12, 20], np.int32),
            ]
            for arr in cases:
                assert encode.runs(arr) == _ref_runs(arr, wide)
    finally:
        encode.WIDE = old_wide


def test_machine_and_encode_bit_exact_across_workers():
    m1, _, _ = _pitz_machine(workers=1)
    m4, _, _ = _pitz_machine(workers=4)
    assert m1.phys == m4.phys
    assert m1.ntiles == m4.ntiles
    assert m1.hwords == m4.hwords
    assert len(m1.mir) == len(m4.mir)

    E1 = encode.Encoded(m1, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=False, workers=1)
    E4 = encode.Encoded(m4, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=False, workers=4)

    L0 = E1.tab.shape[1]
    sh1 = Image.shared_of(m1, E1, {}, {}, 1, 16, {}, L0)
    sh4 = Image.shared_of(m4, E4, {}, {}, 1, 16, {}, L0)
    arr1 = E1.chip_arena(slice(0, 16))
    arr4 = E4.chip_arena(slice(0, 16))
    mem = lambda name: (np.arange(16, dtype=np.int32), np.arange(16, dtype=np.int32), np.zeros(16, dtype=np.int32))
    ch1 = Image.chip_of(E1, E1.tab, slice(0, 16), L0, sh1, mem, arrays=arr1)
    ch4 = Image.chip_of(E4, E4.tab, slice(0, 16), L0, sh4, mem, arrays=arr4)
    assert Image.digest_chip(sh1, ch1) == Image.digest_chip(sh4, ch4)


def test_deadpass_shared_cache_matches_fresh():
    m, _, _ = _pitz_machine(workers=1)
    E = encode.Encoded(m, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=True, workers=1)
    cores = E.cores
    comp = deadpass._compile_mir(m, set(), set(), True)
    ref = deadpass.analyze_deadpass(m, cores, E.consts, E.arena, E.home, tab_stream=True)
    cache = {}
    r0 = deadpass.analyze_deadpass(
        m, cores[:8], E.consts[:8], E.arena[:8], E.home[:8],
        tab_stream=True, comp=comp, core_cache=cache,
    )
    r1 = deadpass.analyze_deadpass(
        m, cores[8:], E.consts[8:], E.arena[8:], E.home[8:],
        tab_stream=True, comp=comp, core_cache=cache,
    )
    assert len(ref) == len(r0) == len(r1)
    np.testing.assert_array_equal(np.concatenate([r0[0], r1[0]], axis=0), ref[0])
    assert r0[1] + r1[1] == ref[1]
    np.testing.assert_array_equal(r0[2], ref[2])
    np.testing.assert_array_equal(r1[2], ref[2])


def test_enc_analysis_cache_invariant_preserved():
    m, _, _ = _pitz_machine(workers=1)
    E1 = encode.Encoded(m, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=False, workers=2)
    assert hasattr(m, "_enc_analysis_cache")
    E2 = encode.Encoded(m, page=True, pdev=16, tab_stream=True, tab_sort=True, tab_dense=530, arena=False, workers=2)
    np.testing.assert_array_equal(E1.kfold, E2.kfold)
    np.testing.assert_array_equal(E1.dp, E2.dp)

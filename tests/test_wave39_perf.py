"""Wave 39: the --l1 auto probes re-stream the same gather tables, so the sorted local sections and dense halves are
memoised across Encoded builds on one Machine. A probe that hits the memo streams the same tables a fresh build does,
and the memo entries are read-only."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def machine():
    import ttfluid.resident.trace as tr
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    tr.FIELD_MAJOR = True
    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32, log=lambda *x: None, ell_order="face")
    prog = build(s, 1, phase=True)
    m = Machine(prog, s.mesh, 3, layout="rcb", tiles=20, chip_cores=3, chip_line=True,
                l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=2, hlate=True, pseg=4, span=2, lsplit=1, log=lambda *x: None)
    return m, prog


def _enc(m, prog):
    from ttfluid.resident.encode import Encoded
    return Encoded(m, page=True, tab_stream=True, tab_sort=True, tab_dense=530, phase=prog.phase_at)


def _forget(m):
    for name in ("_enc_tabstream_memo", "_enc_tabstream_cache"):
        if hasattr(m, name):
            delattr(m, name)


def _tables(E):
    return E.tab.copy(), E.tab_blob.copy(), E.c[:] if isinstance(E.c, list) else np.asarray(E.c).copy()


@pytest.mark.parametrize("k", [1, 0])
def test_probe_with_the_memo_streams_what_a_fresh_build_does(machine, monkeypatch, k):
    monkeypatch.setattr("ttfluid._native.get_lib", lambda: None)
    m, prog = machine
    _forget(m)
    _enc(m, prog)                      # fills the memo, as the first --l1 auto encode does
    m.place(k, lambda *x: None)
    assert getattr(m, "_enc_tabstream_memo", None) is not None
    hit = _tables(_enc(m, prog))
    _forget(m)
    fresh = _tables(_enc(m, prog))
    assert np.array_equal(hit[0], fresh[0]) and np.array_equal(hit[1], fresh[1])
    assert list(hit[2]) == list(fresh[2])


def test_memo_entries_are_read_only(machine, monkeypatch):
    monkeypatch.setattr("ttfluid._native.get_lib", lambda: None)
    m, prog = machine
    _forget(m)
    _enc(m, prog)
    entries = [v for d in m._enc_tabstream_memo[2] for v in d.values()]
    assert entries and not any(v.flags.writeable for v in entries)


def test_encode_probe_l1_words_exact_and_lower_bound(machine):
    """probe=True computes the exact tabstream L1 word count and never exceeds full stream sizes."""
    from ttfluid.resident.encode import Encoded

    m, prog = machine
    m.place(1, lambda *x: None)
    ep = Encoded(m, page=False, tab_stream=True, tab_sort=True, tab_dense=530, phase=prog.phase_at, arena=False, probe=True)
    ef = Encoded(m, page=False, tab_stream=True, tab_sort=True, tab_dense=530, phase=prog.phase_at, arena=False, probe=False)
    assert ep.tab_stream["probe"] is True
    assert ep.tab_stream["l1_words"] == ef.tab_stream["l1_words"]
    assert ep.tab.shape[1] == ef.tab.shape[1]
    assert len(ep.c) <= len(ef.c)
    assert len(ep.b) <= len(ef.b)


def test_amg_level_vectorised_matches_galerkin_and_matched_off_only():
    """Vectorised Level.__init__ and off-diagonal matched() build valid, exact coarse operators."""
    import numpy as np
    from ttfluid.resident import amg

    # 8x8 2D grid graph split across 4 cores
    nx, ny = 8, 8
    n = nx * ny
    nbr = np.tile(np.arange(n, dtype=np.int64)[:, None], (1, 4))
    mask = np.zeros((n, 4), dtype=bool)
    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            for k, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                xx, yy = x + dx, y + dy
                if 0 <= xx < nx and 0 <= yy < ny:
                    nbr[i, k] = yy * nx + xx
                    mask[i, k] = True
    own = np.array([(y // 4) * 2 + (x // 4) for y in range(ny) for x in range(nx)], dtype=np.int64)
    rng = np.random.default_rng(7)
    w = np.where(mask, rng.uniform(0.5, 2.0, size=mask.shape), 0.0)
    # Symmetrise w
    for i in range(n):
        for k in range(4):
            if mask[i, k]:
                j = nbr[i, k]
                opp = k ^ 1
                w[j, opp] = w[i, k]
    aggs = amg.matched(nbr, mask, w, own, passes=2, max_coarse=4)
    assert len(aggs) >= 1
    levels = amg.build(nbr, mask, aggs, w=w, cap=8, owner=own)
    L0 = levels[0]
    # Verify Galerkin A_c = P^T A P via L0.inner, L0.members, L0.layers, L0.flat
    d_fine = w.sum(axis=1) + 0.1
    off_fine = -w
    # Reference P^T A P
    agg = L0.agg
    nc = L0.nc
    Ac_ref = np.zeros((nc, nc), dtype=np.float64)
    for i in range(n):
        Ac_ref[agg[i], agg[i]] += d_fine[i]
        for s in range(4):
            if mask[i, s]:
                Ac_ref[agg[i], agg[nbr[i, s]]] += off_fine[i, s]
    # Evaluate via L0 tables
    q = d_fine.copy()
    for s, rows in L0.inner:
        q[rows] += off_fine[rows, s]
    dc = np.zeros(nc, dtype=np.float64)
    for a_idx, m_rows in L0.members:
        dc[a_idx] += q[m_rows]
    np.testing.assert_allclose(dc, np.diag(Ac_ref), rtol=1e-12, atol=1e-12)
    F = [np.zeros(nf, dtype=np.float64) for nf in L0.nF]
    for c, lay in enumerate(L0.layers):
        for grp in lay:
            for s, lanes, rows in grp:
                F[c][lanes] += off_fine[rows, s]
    Ac_got = np.diag(dc)
    for k, (rows_k, lanes_k) in enumerate(L0.flat):
        vals = F[L0.fslot[k]][lanes_k]
        Ac_got[rows_k, L0.nbr[rows_k, k]] += vals
    np.testing.assert_allclose(Ac_got, Ac_ref, rtol=1e-12, atol=1e-12)

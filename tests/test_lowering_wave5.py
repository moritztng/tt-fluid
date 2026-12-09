"""Bit-exact regression tests for Gate G4 Wave 17a (lowering wave 5) CPU optimizations."""
from pathlib import Path

import numpy as np

from ttfluid.resident import encode, machine
from ttfluid.resident.program import TracedOps, build
from ttfluid.solver import ops as ops_mod
from ttfluid.solver.pimple import is_orthogonal_mesh, open_case

ROOT = Path(__file__).resolve().parents[1]
PITZ = ROOT / "cases" / "pitzDaily"


def _pitz_solver():
    return open_case(PITZ, backend="ell", dtype=np.float32, log=lambda *a: None)


def _pitz_machine(owner=None, **kw):
    s = _pitz_solver()
    prog = build(s, 2, phase=True)
    opts = dict(
        P=16, layout="rcb", fuse=True, lsched=True, sliced=True,
        wplace=3, span=3, dedup=2, gbatch=1, lsplit=2, pseg=4,
        deadpass=True, kfold=True, owner=owner, log=lambda *a: None,
    )
    opts.update(kw)
    return machine.Machine(prog, s.mesh, **opts), prog, s


def test_liveness_bits_matches_set_liveness():
    m, _, _ = _pitz_machine()
    ud_s, li_s, lo_s = machine._liveness(m.mir)
    ud_b, reg_list, _, li_b, lo_b = machine._liveness_bits(m.mir)
    assert ud_s == ud_b
    assert len(li_s) == len(li_b) == len(lo_s) == len(lo_b)
    for a, b in zip(li_s, li_b):
        bits_set = {reg_list[i] for i in range(b.bit_length()) if (b >> i) & 1}
        assert bits_set == a
    for a, b in zip(lo_s, lo_b):
        bits_set = {reg_list[i] for i in range(b.bit_length()) if (b >> i) & 1}
        assert bits_set == a


def test_ir_liveness_bitmask_matches_analysis_liveness():
    from ttfluid.resident import analysis
    s = _pitz_solver()
    prog = build(s, 2, phase=True)
    for strong in (False, True):
        ref = analysis.liveness(prog.code, strong=strong)
        fast = machine._ir_liveness(prog.code, strong=strong)
        assert len(fast) == len(ref)
        for i in (0, 5, len(ref) // 2, len(ref) - 1):
            assert fast[i] == ref[i]
        regs, r2i, _, masks = machine._ir_live_outs_bits(prog.code, strong=strong)
        sample = masks[min(5, len(masks) - 1)]
        bset = machine._BitMaskSet(sample, r2i, extra=(999999,))
        for r in ref[min(5, len(ref) - 1)]:
            assert r in bset
        assert 999999 in bset
        assert -42 not in bset


def test_lazy_adj_and_place_clears_enc_analysis_cache():
    m, _, _ = _pitz_machine()
    # adj must stay lazy (None) until accessed
    assert m._adj_cache is None
    adj = m.adj
    assert m._adj_cache is adj
    for r, nbrs in adj.items():
        for q in nbrs:
            assert r in adj[q]

    # 336f7ac invariant: Machine.place() must clear _enc_analysis_cache
    e = encode.Encoded(
        m, page=True, pdev=16, tab_stream=True, tab_sort=True,
        tab_dense=530, tab_pin=0, workers=4,
    )
    assert e is not None
    m._enc_analysis_cache = {"sentinel": True}
    m.place(list(reversed(range(m.P))))
    assert not hasattr(m, "_enc_analysis_cache")


def test_parallel_rcb_bitexact_and_owner_reuse():
    from concurrent.futures import ThreadPoolExecutor
    s = _pitz_solver()
    m = s.mesh
    faces = (m.owner[:m.nInternalFaces], m.neighbour)
    o1 = machine._rcb_core(m.C, 16, faces=faces, pool=None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        o4 = machine._rcb_core(m.C, 16, faces=faces, pool=pool)
    np.testing.assert_array_equal(o1, o4)
    np.testing.assert_array_equal(o1, machine.rcb(m.C, 16, faces=faces))

    m_fresh, _, _ = _pitz_machine(owner=None)
    m_reuse, _, _ = _pitz_machine(owner=o4)
    cname = m_fresh.prog.cells.name
    np.testing.assert_array_equal(m_fresh.lay.owner[cname], m_reuse.lay.owner[cname])
    assert len(m_fresh.mir) == len(m_reuse.mir)


def test_maps_lazy_halo_pos_and_cache_cleanup():
    m, _, _ = _pitz_machine()
    mp = m.maps
    assert not mp.key2id
    assert not mp._aid2id
    assert not mp._aid_refs
    assert not mp._dig_cache
    assert mp._halo_pos is None
    hp = mp.halo_pos
    assert mp._halo_pos is hp
    assert len(hp) == len(mp.halo_cells)
    for h, q, d in zip(mp.halo_cells, mp.pos, hp):
        assert d == dict(zip(h.tolist(), q.tolist()))
    for mid in range(len(mp.maps)):
        nh = mp.needs_halo(mid)
        assert isinstance(nh, set)
        assert nh == mp.needs_halo(mid)


def test_is_orthogonal_mesh_chunked_matches_direct():
    s = _pitz_solver()
    m = s.mesh
    # Reference direct check
    f = m.nInternalFaces
    d = m.C[m.neighbour] - m.C[m.owner[:f]]
    dn = np.linalg.norm(d, axis=1)
    sf = m.Sf[:f]
    sfn = m.magSf[:f]
    cos_min = float(np.min(np.sum(d * sf, axis=1) / np.maximum(dn * sfn, 1e-30)))
    assert is_orthogonal_mesh(m) == (cos_min > 0.999)


def test_traced_ops_readonly_ell_no_lazy_force_and_bslots():
    s = _pitz_solver()
    ops = s.ops
    e = ops.e
    # Ensure dself/dother are not forced if not already materialized
    e.__dict__.pop("dself", None)
    e.__dict__.pop("dother", None)
    prog = build(s, 1, phase=False)
    assert prog is not None
    assert "dself" not in e.__dict__
    assert "dother" not in e.__dict__
    # Already-materialized read-only arrays should be non-writeable
    for name in ("Sf", "magSf", "internal", "boundary", "mask", "wown", "side"):
        arr = e.__dict__.get(name)
        if isinstance(arr, np.ndarray):
            assert not arr.flags.writeable

    # Verify TracedOps.bslots scalar-tail 0-stride path vs dense reference
    from ttfluid.resident.trace import Space, Tracer
    tr = Tracer(np.float32)
    tops = TracedOps(ops, tr, {"__cells__": Space("cells", e.nCells)})
    like_v = np.zeros((e.nCells, 3), np.float32)
    # All-zero dict -> 0-stride zero broadcast
    z = tops.bslots({k: np.float32(0.0) for k in e.ghost}, like_v)
    assert z.shape == (e.nCells, e.S, 3)
    assert z.strides == (0, 0, 0)
    assert not np.any(z)
    # Scalar-uniform non-zero patch -> 0-stride trailing axis
    first_patch = next(k for k, sl in e.ghost.items() if sl.stop > sl.start)
    sc = tops.bslots({first_patch: np.float32(2.5)}, like_v)
    assert sc.shape == (e.nCells, e.S, 3)
    assert sc.strides[2] == 0
    np.testing.assert_array_equal(sc[..., 0], sc[..., 1])
    np.testing.assert_array_equal(sc[..., 0], sc[..., 2])
    # Vector non-uniform patch -> full (N, S, 3)
    vec = tops.bslots({first_patch: np.array([1.0, 2.0, 3.0], np.float32)}, like_v)
    assert vec.shape == (e.nCells, e.S, 3)
    assert vec.strides[2] != 0
    nz = vec[..., 0] != 0
    assert nz.any()
    np.testing.assert_array_equal(vec[nz, 1], np.float32(2.0))
    np.testing.assert_array_equal(vec[nz, 2], np.float32(3.0))


def test_ops_flux_host_and_zero_broadcast_matrix_bitexact():
    s = _pitz_solver()
    ops = s.ops
    e = ops.e
    # 1. _flux_host all-+0.0 fast path vs reference _dot(Sf, interp(v, vb)) including -0.0 signbits
    u0 = np.zeros((e.nCells, 3), np.float32)
    vb = {k: np.array([1.0, 0.0, 0.0], np.float32) for k in e.ghost}
    ref0 = ops_mod._dot(e.Sf, ops._interp_host(u0, vb, slice(None)))
    fast0 = ops._flux_host(u0, vb)
    np.testing.assert_array_equal(fast0.view(np.uint32), ref0.view(np.uint32))

    # 2. _flux_host non-zero vector field
    rng = np.random.default_rng(42)
    u1 = rng.standard_normal((e.nCells, 3)).astype(np.float32)
    ref1 = ops_mod._dot(e.Sf, ops._interp_host(u1, vb, slice(None)))
    fast1 = ops._flux_host(u1, vb)
    np.testing.assert_array_equal(fast1.view(np.uint32), ref1.view(np.uint32))

    # 3. _scale_bc with 0-stride trailing axis
    s_arr = rng.standard_normal((e.nCells, e.S)).astype(np.float32)
    ic_base = rng.standard_normal((e.nCells, e.S, 1)).astype(np.float32)
    ic_0s = np.broadcast_to(ic_base, (e.nCells, e.S, 3))
    bc_0s = np.broadcast_to(np.zeros(1, np.float32), (e.nCells, e.S, 3))
    out_ic, out_bc = ops._scale_bc(s_arr, ic_0s, bc_0s)
    assert out_ic.strides[2] == 0
    np.testing.assert_array_equal(out_ic, s_arr[..., None] * ic_0s)
    np.testing.assert_array_equal(out_bc, np.zeros_like(ic_0s))

    # 4. EllMatrix zero-broadcast off/bdiag/bsrc + setValues copy-on-write guard
    p = s.p
    mat = ops_mod.EllMatrix(ops, p)
    assert mat.off.strides == (0, 0)
    assert mat.bdiag.strides == (0, 0)
    assert mat.bsrc.strides == (0, 0)
    mat.diag[0] = np.float32(2.0)
    mat.setValues(np.array([0]), np.array([1.25], np.float32))
    assert mat.off.flags.writeable
    assert mat.diag[0] == np.float32(2.0)
    assert mat.source[0] == np.float32(2.5)

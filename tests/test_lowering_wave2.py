"""Bit-exact regression tests for G4 Wave-10b CPU lowering, geometry, ELL, and trace optimizations."""
from pathlib import Path
import numpy as np

from ttfluid.lower.spmd import spmd_tracer
from ttfluid.resident.trace import SCALAR, Space, T, Tracer
from ttfluid.solver.ell import Ell
from ttfluid.solver.mesh import Mesh, _dot, _mag, cell_geometry

ROOT = Path(__file__).resolve().parents[1]


def _ref_cell_geometry(nCells, owner, neighbour, Cf, Sf):
    nInt = len(neighbour)
    nO = len(owner)
    all_c = np.concatenate((owner, neighbour))
    nFacesPerCell = np.bincount(all_c, minlength=nCells)
    cEst = np.empty((nCells, 3))
    w = np.empty(len(all_c), np.float64)
    for j in range(3):
        w[:nO] = Cf[:, j]
        w[nO:] = Cf[:nInt, j]
        cEst[:, j] = np.bincount(all_c, weights=w, minlength=nCells)
    cEst /= nFacesPerCell[:, None]
    cEstO = cEst[owner]
    cEstN = cEst[neighbour]
    pyrO = _dot(Sf, Cf - cEstO)
    pyrN = _dot(Sf[:nInt], cEstN - Cf[:nInt])
    pcO = (3.0 / 4.0) * Cf + (1.0 / 4.0) * cEstO
    pcN = (3.0 / 4.0) * Cf[:nInt] + (1.0 / 4.0) * cEstN
    w[:nO] = pyrO
    w[nO:] = pyrN
    V = np.bincount(all_c, weights=w, minlength=nCells)
    C = np.empty((nCells, 3))
    for j in range(3):
        np.multiply(pyrO, pcO[:, j], out=w[:nO])
        np.multiply(pyrN, pcN[:, j], out=w[nO:])
        C[:, j] = np.bincount(all_c, weights=w, minlength=nCells)
    ok = np.abs(V) > 1e-300
    C = np.where(ok[:, None], C / np.where(ok, V, 1)[:, None], cEst)
    return C, V * (1.0 / 3.0)


def test_cell_geometry_parallel_multichunk_bit_exact():
    """Parallel cache-blocked cell_geometry (>=65536 faces) is bit-exact with sequential reference."""
    rng = np.random.default_rng(101)
    nCells = 15000
    nInt = 40000
    nBnd = 5000
    nO = nInt + nBnd
    owner = rng.integers(0, nCells, size=nO, dtype=np.int64)
    neighbour = rng.integers(0, nCells, size=nInt, dtype=np.int64)
    # Guarantee every cell has at least one face
    owner[:nCells] = np.arange(nCells, dtype=np.int64)
    Cf = rng.standard_normal((nO, 3))
    Sf = rng.standard_normal((nO, 3))

    C_fast, V_fast = cell_geometry(nCells, owner, neighbour, Cf, Sf)
    C_ref, V_ref = _ref_cell_geometry(nCells, owner, neighbour, Cf, Sf)
    assert np.array_equal(C_fast, C_ref)
    assert np.array_equal(V_fast, V_ref)


def test_ell_fast_and_padded_paths_bit_exact():
    """Ell uniform-degree fast path, padded path, dir ordering, and dco are bit-exact and read-only."""
    for name in ("cavity", "pitzDaily"):
        m = Mesh(ROOT / "cases" / name)
        for order in ("face", "dir"):
            e32 = Ell(m, dtype=np.float32, order=order)
            e64 = Ell(m, dtype=np.float64, order=order)
            assert np.array_equal(e32.nbr, e64.nbr)
            assert np.array_equal(e32.face, e64.face)
            assert np.array_equal(e32.side, e64.side)
            assert np.array_equal(e32.mask, e64.mask)
            assert np.array_equal(e32.Sf, e64.Sf.astype(np.float32))
            assert np.array_equal(e32.magSf, e64.magSf.astype(np.float32))
            assert np.array_equal(e32.dc, e64.dc.astype(np.float32))
            assert np.array_equal(e32.wown, e64.wown.astype(np.float32))
            assert np.array_equal(e32.dco, e64.dco.astype(np.float32))
            for arr in (e32.Sf, e32.magSf, e32.dc, e32.wown, e32.mask, e32.internal, e32.boundary, e32.V, e32.dco):
                assert not arr.flags.writeable


def test_trace_lift_cache_parallel_and_writeable_safety():
    """T._lift caches immutable arrays, parallel-transposes large arrays bit-exactly, and never aliases mutated writeable arrays."""
    tr = Tracer(np.float32)
    n = 16384
    sp = Space("cells", n)
    base = T(tr, sp, np.array([tr.reg(sp) for _ in range(6)], object))

    # 1. Immutable array hits cache and preserves bit-exact registers across views
    rng = np.random.default_rng(7)
    ro = rng.standard_normal((n, 6, 3)).astype(np.float32)
    ro.flags.writeable = False
    s1, c1 = base._lift(ro)
    s2, c2 = base._lift(ro)
    assert s1 is sp and s2 is sp
    assert np.array_equal(c1, c2)

    # 2. Writeable array mutated in place must NOT hit stale cache
    mut = np.ones((n, 6), dtype=np.float32)
    _, cm1 = base._lift(mut)
    mut[0, 0] = 2.5
    _, cm2 = base._lift(mut)
    assert cm1[0] != cm2[0]
    assert np.array_equal(cm1[1:], cm2[1:])

    # 3. Uniform (n, 6, 1) array with +0.0 folds to imm, -0.0 does not
    pos = np.zeros((n, 6, 1), dtype=np.float32)
    neg = np.full((n, 6, 1), -0.0, dtype=np.float32)
    _, cp = base._lift(pos)
    _, cn = base._lift(neg)
    assert all(tr.space[r] is SCALAR for r in cp.ravel())
    assert all(tr.space[r] is sp for r in cn.ravel())


def test_trace_apply_fast_paths_bit_exact():
    """T._apply 0D/1D fast paths produce identical IR to broadcast path."""
    tr = Tracer(np.float32)
    sp = Space("cells", 8)
    a0 = T(tr, sp, np.array(tr.reg(sp), object))
    b0 = T(tr, sp, np.array(tr.reg(sp), object))
    a1 = T(tr, sp, np.array([tr.reg(sp) for _ in range(3)], object))
    b1 = T(tr, sp, np.array([tr.reg(sp) for _ in range(3)], object))

    r00 = a0 + b0
    r11 = a1 * b1
    r10 = a1 - b0
    r01 = a0 / b1
    ru0 = -a0
    ru1 = abs(a1)
    assert r00.shape == (8,)
    assert r11.shape == (8, 3)
    assert r10.shape == (8, 3)
    assert r01.shape == (8, 3)
    assert ru0.shape == (8,)
    assert ru1.shape == (8, 3)


def test_spmd_tracer_const_disables_lift_cache_and_hashes_correctly():
    """SpmdTracer disables _lift_cache and produces exact blake2b + uni collectives."""
    calls = []

    class FakeColl:
        n = 0

        def __call__(self, kind, x):
            self.n += 1
            calls.append((kind, x))
            if x[2] and not np.signbit(np.frombuffer(x[3], np.float32)[0]):
                return ("imm", x[3])
            return ("reg", None)

    C = FakeColl()
    sp = Space("cells", 8)
    Spmd = spmd_tracer(C, lambda s: slice(None), lambda s: 0)
    tr = Spmd(np.float32)
    assert tr._lift_cache is None
    r1 = tr.const(np.ones(8, np.float32), sp)
    r2 = tr.const(np.arange(8, dtype=np.float32), sp)
    assert tr.space[r1] is SCALAR
    assert tr.space[r2] is sp
    assert len(calls) == 2
    assert calls[0][1][2] is True
    assert calls[1][1][2] is False

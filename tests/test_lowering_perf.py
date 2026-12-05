"""Bit-exactness regression tests for CPU parsing, geometry, tracing, and sparse image helpers."""
from pathlib import Path
import numpy as np

from ttfluid.lower.image import PAGE, _npy_head, _save_sparse, _used_pages
from ttfluid.resident.trace import SCALAR, Space, Tracer
from ttfluid.solver import foamio
from ttfluid.solver.ell import Ell
from ttfluid.solver.mesh import ROOTVSMALL, VSMALL, Mesh, _dot, _mag, cell_geometry, face_geometry

ROOT = Path(__file__).resolve().parents[1]


def _ref_face_geometry(points, offs, flat):
    nf = len(offs) - 1
    sizes = np.diff(offs)
    Cf = np.empty((nf, 3))
    Sf = np.empty((nf, 3))
    for k in np.unique(sizes):
        idx = np.nonzero(sizes == k)[0]
        pts = points[flat[offs[idx][:, None] + np.arange(k)]]
        if k == 3:
            Cf[idx] = (1.0 / 3.0) * (pts[:, 0] + pts[:, 1] + pts[:, 2])
            Sf[idx] = 0.5 * np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
            continue
        fc = pts[:, 0].copy()
        for i in range(1, k):
            fc += pts[:, i]
        fc /= k
        sumN = np.zeros((len(idx), 3))
        sumA = np.zeros(len(idx))
        sumAc = np.zeros((len(idx), 3))
        for i in range(k):
            this, nxt = pts[:, i], pts[:, (i + 1) % k]
            c = this + nxt + fc
            n = np.cross(nxt - this, fc - this)
            a = _mag(n)
            sumN += n
            sumA += a
            sumAc += a[:, None] * c
        ok = sumA >= ROOTVSMALL
        Cf[idx] = np.where(ok[:, None], (1.0 / 3.0) * sumAc / np.where(ok, sumA, 1)[:, None], fc)
        Sf[idx] = np.where(ok[:, None], 0.5 * sumN, 0.0)
    return Cf, Sf


def _ref_cell_geometry(nCells, owner, neighbour, Cf, Sf):
    nInt = len(neighbour)
    nFacesPerCell = np.bincount(owner, minlength=nCells) + np.bincount(neighbour, minlength=nCells)
    cEst = np.zeros((nCells, 3))
    np.add.at(cEst, owner, Cf)
    np.add.at(cEst, neighbour, Cf[:nInt])
    cEst /= nFacesPerCell[:, None]

    pyrO = _dot(Sf, Cf - cEst[owner])
    pyrN = _dot(Sf[:nInt], cEst[neighbour] - Cf[:nInt])
    pcO = (3.0 / 4.0) * Cf + (1.0 / 4.0) * cEst[owner]
    pcN = (3.0 / 4.0) * Cf[:nInt] + (1.0 / 4.0) * cEst[neighbour]
    C = np.zeros((nCells, 3))
    V = np.zeros(nCells)
    np.add.at(C, owner, pyrO[:, None] * pcO)
    np.add.at(V, owner, pyrO)
    np.add.at(C, neighbour, pyrN[:, None] * pcN)
    np.add.at(V, neighbour, pyrN)
    ok = np.abs(V) > VSMALL
    C = np.where(ok[:, None], C / np.where(ok, V, 1)[:, None], cEst)
    return C, V * (1.0 / 3.0)


def test_foamio_faces_polyhedral_and_comments(tmp_path):
    """read_faces handles mixed polygon sizes, comments, and empty lists bit-for-bit."""
    f = tmp_path / "faces"
    f.write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class faceList;\n    object faces;\n}\n"
        "4\n(\n"
        "3(0 1 2) // triangle\n"
        "4(1 2 3 4)\n"
        "5(0 1 2 3 4) /* pentagon */\n"
        "3(4 3 0)\n"
        ")\n"
    )
    offs, flat = foamio.read_faces(f)
    assert np.array_equal(offs, np.array([0, 3, 7, 12, 15], dtype=np.int64))
    assert np.array_equal(flat, np.array([0, 1, 2, 1, 2, 3, 4, 0, 1, 2, 3, 4, 4, 3, 0], dtype=np.int64))

    f0 = tmp_path / "faces0"
    f0.write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class faceList;\n    object faces;\n}\n0()\n"
    )
    o0, fl0 = foamio.read_faces(f0)
    assert np.array_equal(o0, np.array([0], dtype=np.int64)) and len(fl0) == 0


def test_foamio_read_field_ascii_nonuniform(tmp_path):
    """read_field parses large ASCII nonuniform scalar and vector lists via the fast path."""
    rng = np.random.default_rng(7)
    u_vals = rng.standard_normal((200, 3))
    p_vals = rng.standard_normal(200)
    uf = tmp_path / "U"
    pf = tmp_path / "p"
    foamio.write_field(uf, "U", "volVectorField", [0, 1, -1, 0, 0, 0, 0], u_vals,
                       {"wall": {"type": "fixedValue", "value": u_vals[:10]}})
    foamio.write_field(pf, "p", "volScalarField", [0, 2, -2, 0, 0, 0, 0], p_vals,
                       {"wall": {"type": "fixedValue", "value": p_vals[:10]}})
    du = foamio.read_field(uf)
    dp = foamio.read_field(pf)
    assert np.allclose(du["internal"], u_vals, rtol=1e-9, atol=1e-12)
    assert np.allclose(du["boundary"]["wall"]["value"], u_vals[:10], rtol=1e-9, atol=1e-12)
    assert np.allclose(dp["internal"], p_vals, rtol=1e-9, atol=1e-12)
    assert np.allclose(dp["boundary"]["wall"]["value"], p_vals[:10], rtol=1e-9, atol=1e-12)


def test_mesh_geometry_bit_exact_on_real_cases_and_multichunk():
    """face_geometry and cell_geometry match the sequential OpenFOAM reference bit-for-bit."""
    for name in ("cavity", "pitzDaily"):
        m = Mesh(ROOT / "cases" / name)
        Cf_ref, Sf_ref = _ref_face_geometry(m.points, m.face_offsets, m.face_points)
        C_ref, V_ref = _ref_cell_geometry(m.nCells, m.owner, m.neighbour, Cf_ref, Sf_ref)
        assert np.array_equal(m.allCf, Cf_ref)
        assert np.array_equal(m.allSf, Sf_ref)
        assert np.array_equal(m.C, C_ref)
        assert np.array_equal(m.V, V_ref)

    # Multi-chunk (> 32768 faces) mixed tri + quad synthetic test
    rng = np.random.default_rng(11)
    n_tri, n_quad = 20000, 25000
    pts = rng.standard_normal((10000, 3))
    tri_idx = rng.integers(0, len(pts), size=(n_tri, 3), dtype=np.int64)
    quad_idx = rng.integers(0, len(pts), size=(n_quad, 4), dtype=np.int64)
    sizes = np.concatenate([np.full(n_tri, 3, np.int64), np.full(n_quad, 4, np.int64)])
    offs = np.zeros(len(sizes) + 1, np.int64)
    np.cumsum(sizes, out=offs[1:])
    flat = np.concatenate([tri_idx.ravel(), quad_idx.ravel()])
    Cf_fast, Sf_fast = face_geometry(pts, offs, flat)
    Cf_ref, Sf_ref = _ref_face_geometry(pts, offs, flat)
    assert np.array_equal(Cf_fast, Cf_ref)
    assert np.array_equal(Sf_fast, Sf_ref)


def test_tracer_const_bit_exact_and_no_aliasing():
    """Tracer.const deduplicates bit-identically, preserves -0.0, and does not alias view inputs."""
    tr = Tracer(np.float32)
    sp = Space("cells", 16)
    a = np.arange(16, dtype=np.float32)
    b = a.copy()
    r1 = tr.const(a, sp)
    r2 = tr.const(b, sp)
    assert r1 == r2

    # Uniform +0.0 folds to SCALAR immediate; uniform -0.0 does not
    pos_zero = np.zeros(16, dtype=np.float32)
    neg_zero = np.full(16, -0.0, dtype=np.float32)
    rp = tr.const(pos_zero, sp)
    rn = tr.const(neg_zero, sp)
    assert tr.space[rp] is SCALAR
    assert tr.space[rn] is sp and rn != rp

    # View passed to const() is copied on miss so mutating the parent cannot corrupt tr.code
    mat = np.arange(32, dtype=np.float32).reshape(2, 16)
    r_view = tr.const(mat[1], sp)
    expected = mat[1].copy()
    mat[1] = -999.0
    stored = dict((ins[1], ins[2]) for ins in tr.code if ins[0] == "const")[r_view]
    assert np.array_equal(stored, expected)


def test_used_pages_uint64_matches_byte_scan(tmp_path):
    """_used_pages uint64 fast path matches byte-level scan and _save_sparse matches np.save."""
    rng = np.random.default_rng(19)
    for arr in (
        np.zeros(0, np.float32),
        np.zeros((3, 5000), np.uint32),
        (rng.random((32, 4096)) > 0.95).astype(np.float32) * (np.arange(32) % 4 == 0)[:, None],
    ):
        b = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)[PAGE - len(_npy_head(arr)):]
        n = len(b) // PAGE
        ref = np.r_[b[:n * PAGE].reshape(n, PAGE).any(1), b[n * PAGE:].any() if len(b) > n * PAGE else np.zeros(0, bool)]
        assert np.array_equal(_used_pages(arr), ref)
        np.save(tmp_path / "ref.npy", arr)
        _save_sparse(tmp_path / "sp.npy", arr)
        assert (tmp_path / "ref.npy").read_bytes() == (tmp_path / "sp.npy").read_bytes()


def test_ell_fp32_builds_cleanly_on_real_cases():
    for name in ("cavity", "pitzDaily"):
        m = Mesh(ROOT / "cases" / name)
        e32 = Ell(m, dtype=np.float32)
        e64 = Ell(m, dtype=np.float64)
        assert np.array_equal(e32.Sf, e64.Sf.astype(np.float32))
        assert np.array_equal(e32.magSf, e64.magSf.astype(np.float32))
        assert np.array_equal(e32.dc, e64.dc.astype(np.float32))
        assert np.array_equal(e32.wown, e64.wown.astype(np.float32))

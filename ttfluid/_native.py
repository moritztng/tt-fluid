"""On-demand OpenMP C++ accelerator for host case preparation (mesh, wall distance, ELL, AMG, trace, encode).

Compiles ttfluid/_prep_native.cpp once per source hash into ~/.cache/tt-fluid/prep_<sha16>.so (under an atomic flock
and rename) with `-O3 -fopenmp -fno-fast-math -ffp-contract=off`, so every floating-point kernel matches the pure
Python/numpy fallback bit-for-bit. Set CFD_NO_NATIVE=1 (or run without g++) to use the pure-Python fallback.
"""
import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False

_C_I64 = ctypes.c_int64
_C_I32 = ctypes.c_int32
_C_INT = ctypes.c_int
_C_F64 = ctypes.c_double
_C_VP = ctypes.c_void_p


def _ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def _configure(lib):
    lib.face_geometry_f64.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.cell_geometry_f64.argtypes = [_C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.mesh_internal_metrics_f64.argtypes = [
        _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
    ]
    lib.wall_mesh_wave_f64.argtypes = [
        _C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_VP, _C_VP, _C_F64, _C_VP,
    ]
    lib.wall_face_dist_f64.argtypes = [
        _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
    ]
    for fn in (lib.ell_build_f32_i32, lib.ell_build_f64_i32):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64, _C_I64, _C_INT,
            _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
    for fn in (lib.ell_slot_vec_f32_i32, lib.ell_slot_vec_f64_i32):
        fn.argtypes = [
            _C_INT, _C_I64, _C_I64, _C_I64,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
    for fn in (lib.ell_grad_host_f32_i32, lib.ell_grad_host_f64_i32):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
    for fn in (lib.ell_cell_limited_f32_i32, lib.ell_cell_limited_f64_i32):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64, _C_F64,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP,
        ]
    for fn in (lib.ell_flux_host_f32_i32, lib.ell_flux_host_f64_i32):
        fn.argtypes = [
            _C_I64, _C_I64,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
    lib.amg_handshake_parallel.argtypes = [
        _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_F64, _C_INT, _C_VP,
    ]
    lib.amg_handshake_parallel.restype = _C_I64
    lib.amg_galerkin_off_csr.argtypes = [
        _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ctypes.POINTER(_C_VP), ctypes.POINTER(_C_VP),
    ]
    lib.amg_galerkin_off_csr.restype = _C_I64
    lib.amg_ell_to_csr.argtypes = [
        _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ctypes.POINTER(_C_VP), ctypes.POINTER(_C_VP),
    ]
    lib.amg_ell_to_csr.restype = _C_I64
    lib.native_free.argtypes = [_C_VP]
    lib.hash128_bytes.argtypes = [_C_VP, _C_I64, _C_VP]
    for fn in (lib.trace_extract_cols_f32_from_f32, lib.trace_extract_cols_f32_from_f64,
               lib.trace_extract_cols_f32_from_u8):
        fn.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.bytes_equal.argtypes = [_C_VP, _C_VP, _C_I64]
    lib.bytes_equal.restype = _C_INT
    _PV = ctypes.POINTER(_C_VP)
    for fn in (lib.amg_level_build_i32, lib.amg_level_build_i64):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64,
            _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I64, _C_VP, _C_I64, _C_VP, _C_INT,
            _C_VP, _C_VP, _C_VP, _C_VP,
            _PV, _PV, _PV, _PV, _PV,
            _PV, _PV, _PV,
            _PV, _PV, _PV,
            _PV, _PV,
            _PV, _PV, _PV,
        ]
    lib.rcm_group_edges.argtypes = [
        _C_I64, _C_I64, _C_I64,
        _C_VP, _C_VP, _C_VP,
        _C_VP, _C_VP, _C_VP,
        _PV, _PV,
    ]
    lib.maps_prep_one.argtypes = [
        _C_I64, _C_I64,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        _C_VP, _C_VP,
        _PV, _PV, _PV, _PV,
    ]
    lib.maps_build_tab_one.argtypes = [
        _C_I64, _C_I64,
        _C_VP, _C_VP,
        _C_INT, _C_I64, _C_I64, _C_I64,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        _C_VP,
        _PV, _PV, _PV, _PV, _PV, _PV, _PV,
    ]
    for fn in (lib.encode_tables_map_u32, lib.encode_tables_map_i64):
        fn.argtypes = [
            _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I64, _C_VP, _C_VP, _C_INT,
            _C_I64, _C_I64, _C_VP, _C_INT, _C_VP, _PV,
        ]
    for fn in (lib.encode_tables_assemble_u32, lib.encode_tables_assemble_i64):
        fn.argtypes = [_C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    for fn in (lib.encode_stream_tables_u32, lib.encode_stream_tables_i64):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64, _C_I64,
            _C_I64, _C_I64, _C_I64, _C_I64, _C_INT, _C_INT,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _PV, _PV,
        ]
        fn.restype = _C_INT
    lib.chip_arena_scatter_f32.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_I64]
    lib.chip_arena_scatter_bf16.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_I64]
    lib.kfold_batch_u32.argtypes = [_C_I64, _C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_I64]
    lib.uniform_pages_u32.argtypes = [_C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP]
    lib.map_tile_counts.argtypes = [
        _C_I64, _C_I64, _C_I64, _C_INT, _C_VP,
        _C_I64, _C_VP, _C_VP, _C_VP,
        _C_I64, _C_VP, _C_VP, _C_INT,
        _C_VP, _C_VP, _C_VP,
    ]
    lib.used_pages_4k.argtypes = [_C_VP, _C_I64, _C_VP]
    return lib


def get_lib():
    global _LIB, _TRIED
    if os.environ.get("CFD_NO_NATIVE") in ("1", "true", "yes"):
        return None
    if _TRIED:
        return _LIB
    _TRIED = True
    src = Path(__file__).resolve().parent / "_prep_native.cpp"
    if not src.is_file():
        return None
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None
    src_bytes = src.read_bytes()
    tag = hashlib.sha256(src_bytes + b"|v1|").hexdigest()[:16]
    cache_dir = Path(os.environ.get("TTFLUID_NATIVE_CACHE", Path.home() / ".cache" / "tt-fluid"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / f"ttfluid-native-{os.getuid()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"prep_{tag}.so"
    if not so_path.is_file():
        lock_path = cache_dir / f"prep_{tag}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if not so_path.is_file():
                tmp_so = cache_dir / f".prep_{tag}.{os.getpid()}.so"
                cmd = [
                    cxx, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC",
                    "-fno-fast-math", "-ffp-contract=off",
                    str(src), "-o", str(tmp_so),
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if res.returncode != 0:
                    tmp_so.unlink(missing_ok=True)
                    return None
                os.replace(tmp_so, so_path)
    try:
        _LIB = _configure(ctypes.CDLL(str(so_path)))
    except OSError:
        _LIB = None
    return _LIB


def hash128(a):
    """Fast deterministic 128-bit content hash of a contiguous numpy array (bytes of length 16)."""
    lib = get_lib()
    ac = np.ascontiguousarray(a)
    if lib is None:
        return hashlib.blake2b(ac.reshape(-1).view(np.uint8), digest_size=16).digest()
    out = np.empty(2, np.uint64)
    lib.hash128_bytes(_ptr(ac), ac.nbytes, _ptr(out))
    return out.tobytes()


def array_bytes_equal(a, b):
    lib = get_lib()
    if lib is None or a.nbytes != b.nbytes:
        return np.array_equal(a, b)
    ac = np.ascontiguousarray(a)
    bc = np.ascontiguousarray(b)
    return bool(lib.bytes_equal(_ptr(ac), _ptr(bc), ac.nbytes))


def face_geometry(points, offs, flat):
    lib = get_lib()
    if lib is None:
        return None
    nf = len(offs) - 1
    pts = np.ascontiguousarray(points, np.float64)
    of = np.ascontiguousarray(offs, np.int64)
    fl = np.ascontiguousarray(flat, np.int64)
    Cf = np.empty((nf, 3), np.float64)
    Sf = np.empty((nf, 3), np.float64)
    lib.face_geometry_f64(nf, _ptr(pts), _ptr(of), _ptr(fl), _ptr(Cf), _ptr(Sf))
    return Cf, Sf


def cell_geometry(nCells, owner, neighbour, Cf, Sf):
    lib = get_lib()
    if lib is None:
        return None
    own = np.ascontiguousarray(owner, np.int64)
    nei = np.ascontiguousarray(neighbour, np.int64)
    cf = np.ascontiguousarray(Cf, np.float64)
    sf = np.ascontiguousarray(Sf, np.float64)
    C = np.empty((nCells, 3), np.float64)
    V = np.empty(nCells, np.float64)
    lib.cell_geometry_f64(nCells, len(own), len(nei), _ptr(own), _ptr(nei), _ptr(cf), _ptr(sf), _ptr(C), _ptr(V))
    return C, V


def mesh_internal_metrics(Sf, Cf, C, own, nei):
    lib = get_lib()
    if lib is None:
        return None
    nInt = len(nei)
    o = np.ascontiguousarray(own, np.int64)
    n = np.ascontiguousarray(nei, np.int64)
    cc = np.ascontiguousarray(C, np.float64)
    cf = np.ascontiguousarray(Cf, np.float64)
    sf = np.ascontiguousarray(Sf, np.float64)
    magSf = np.empty(nInt, np.float64)
    weights = np.empty(nInt, np.float64)
    delta = np.empty((nInt, 3), np.float64)
    deltaCoeffs = np.empty(nInt, np.float64)
    nonOrthDeltaCoeffs = np.empty(nInt, np.float64)
    nonOrthCorrectionVectors = np.empty((nInt, 3), np.float64)
    lib.mesh_internal_metrics_f64(
        nInt, _ptr(o), _ptr(n), _ptr(cc), _ptr(cf), _ptr(sf),
        _ptr(magSf), _ptr(weights), _ptr(delta), _ptr(deltaCoeffs),
        _ptr(nonOrthDeltaCoeffs), _ptr(nonOrthCorrectionVectors),
    )
    return magSf, weights, delta, deltaCoeffs, nonOrthDeltaCoeffs, nonOrthCorrectionVectors


def wall_mesh_wave(nC, owner, neighbour, allCf, C, wf, tol):
    lib = get_lib()
    if lib is None:
        return None
    own = np.ascontiguousarray(owner, np.int64)
    nei = np.ascontiguousarray(neighbour, np.int64)
    cf = np.ascontiguousarray(allCf, np.float64)
    cc = np.ascontiguousarray(C, np.float64)
    wfa = np.ascontiguousarray(wf, np.int64)
    nF = len(own)
    nI = len(nei)
    cid = np.full(nF, -1, np.int64)
    if len(wfa):
        _, fi, inv = np.unique(cf[wfa], axis=0, return_index=True, return_inverse=True)
        cid[wfa] = wfa[fi[inv.ravel()]]
    y_out = np.empty(nC, np.float64)
    lib.wall_mesh_wave_f64(nC, nF, nI, _ptr(own), _ptr(nei), _ptr(cf), _ptr(cc), len(wfa), _ptr(wfa), _ptr(cid), float(tol), _ptr(y_out))
    return y_out


def wall_face_dist(points, C, woff, wpt, wn, wctr, c, g):
    lib = get_lib()
    if lib is None:
        return None
    N = len(c)
    if N == 0:
        return np.empty(0, np.float64)
    cc = np.ascontiguousarray(C, np.float64)
    pts = np.ascontiguousarray(points, np.float64)
    wo = np.ascontiguousarray(woff, np.int64)
    wp = np.ascontiguousarray(wpt, np.int64)
    wna = np.ascontiguousarray(wn, np.int64)
    wc = np.ascontiguousarray(wctr, np.float64)
    ca = np.ascontiguousarray(c, np.int64)
    ga = np.ascontiguousarray(g, np.int64)
    out = np.empty(N, np.float64)
    lib.wall_face_dist_f64(N, _ptr(cc), _ptr(pts), _ptr(wo), _ptr(wp), _ptr(wna), _ptr(wc), _ptr(ca), _ptr(ga), _ptr(out))
    return out


def ell_build(nC, own, nei, bcells, m_Sf, gS, m_magSf, m_nodc, g_dc, m_weights, dtype=np.float32, dir_order=False):
    lib = get_lib()
    if lib is None:
        return None
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        return None
    o = np.ascontiguousarray(own, np.int64)
    n = np.ascontiguousarray(nei, np.int64)
    bc = np.ascontiguousarray(bcells, np.int64)
    nInt = len(n)
    nGhost = len(bc)
    counts = np.bincount(o, minlength=nC) + np.bincount(n, minlength=nC)
    if nGhost:
        counts += np.bincount(bc, minlength=nC)
    S = int(counts.max()) if nC else 0
    nbr = np.empty((nC, S), np.int32)
    mask_u8 = np.empty((nC, S), np.uint8)
    face = np.empty((nC, S), np.int32)
    side = np.empty((nC, S), np.int8)
    Sf = np.empty((nC, S, 3), dt)
    magSf = np.empty((nC, S), dt)
    dc = np.empty((nC, S), dt)
    wown = np.empty((nC, S), dt)
    msf = np.ascontiguousarray(m_Sf, np.float64)
    mmag = np.ascontiguousarray(m_magSf, np.float64)
    mnodc = np.ascontiguousarray(m_nodc, np.float64)
    mw = np.ascontiguousarray(m_weights, np.float64)
    gs = np.ascontiguousarray(gS, np.float64)
    gdc = np.ascontiguousarray(g_dc, np.float64)
    fn = lib.ell_build_f32_i32 if dt == np.float32 else lib.ell_build_f64_i32
    fn(
        nC, nInt, nGhost, S, 1 if dir_order else 0,
        _ptr(o), _ptr(n), _ptr(bc),
        _ptr(msf), _ptr(mmag), _ptr(mnodc), _ptr(mw), _ptr(gs), _ptr(gdc),
        _ptr(nbr), _ptr(mask_u8), _ptr(face), _ptr(side),
        _ptr(Sf), _ptr(magSf), _ptr(dc), _ptr(wown),
    )
    mask = mask_u8.view(bool)
    nTot = 2 * nInt + nGhost
    padding = 0.0 if nTot == nC * S else float(nC * S - nTot) / float(nC * S)
    return S, nbr, face, side, mask, Sf, magSf, dc, wown, padding


def ell_slot_vec(e, r0, r1, kind):
    lib = get_lib()
    if lib is None or e.face.dtype != np.int32:
        return None
    dt = np.dtype(e.dtype)
    if dt not in (np.float32, np.float64):
        return None
    out = np.empty((r1 - r0, e.S, 3), dt)
    m = e.mesh
    inner = np.ascontiguousarray(e.inner, np.uint8)
    bnd = np.ascontiguousarray(e.boundary, np.uint8)
    face = np.ascontiguousarray(e.face, np.int32)
    nbr = np.ascontiguousarray(e.nbr, np.int32)
    side = np.ascontiguousarray(e.side, np.int8)
    mC = np.ascontiguousarray(m.C, np.float64)
    mCf = np.ascontiguousarray(m.Cf, np.float64)
    mCorr = np.ascontiguousarray(m.nonOrthCorrectionVectors, np.float64)
    gCf = np.ascontiguousarray(e._gCf, np.float64)
    fn = lib.ell_slot_vec_f32_i32 if dt == np.float32 else lib.ell_slot_vec_f64_i32
    fn(kind, r0, r1, e.S, _ptr(inner), _ptr(bnd), _ptr(face), _ptr(nbr), _ptr(side), _ptr(mC), _ptr(mCf), _ptr(mCorr), _ptr(gCf), _ptr(out))
    return out


def ell_grad_host(ops, x, gh):
    lib = get_lib()
    e = ops.e
    if lib is None or ops.cnbr.dtype != np.int32 or ops.gk.dtype != np.int32:
        return None
    dt = np.dtype(ops.dtype)
    if dt not in (np.float32, np.float64):
        return None
    nComp = 1 if x.ndim == 1 else x.shape[1]
    if nComp not in (1, 3):
        return None
    xa = np.ascontiguousarray(x, dt)
    gha = np.ascontiguousarray(gh, dt)
    cnbr = np.ascontiguousarray(ops.cnbr, np.int32)
    gk = np.ascontiguousarray(ops.gk, np.int32)
    mask = np.ascontiguousarray(e.mask, np.uint8)
    bnd = np.ascontiguousarray(e.boundary, np.uint8)
    side = np.ascontiguousarray(e.side, np.int8)
    wown = np.ascontiguousarray(e.wown, dt)
    Sf = np.ascontiguousarray(e.Sf, dt)
    V = np.ascontiguousarray(e.V, dt)
    out = np.empty((e.nCells, 3) + xa.shape[1:], dt)
    fn = lib.ell_grad_host_f32_i32 if dt == np.float32 else lib.ell_grad_host_f64_i32
    fn(e.nCells, e.S, nComp, _ptr(xa), _ptr(gha), _ptr(cnbr), _ptr(gk), _ptr(mask), _ptr(bnd), _ptr(side), _ptr(wown), _ptr(Sf), _ptr(V), _ptr(out))
    return out


def ell_cell_limited(ops, x, g, gh, k_lim):
    lib = get_lib()
    e = ops.e
    if lib is None or ops.cnbr.dtype != np.int32 or ops.gk.dtype != np.int32 or e.face.dtype != np.int32:
        return None
    dt = np.dtype(ops.dtype)
    if dt not in (np.float32, np.float64):
        return None
    nComp = 1 if x.ndim == 1 else x.shape[1]
    if nComp not in (1, 3):
        return None
    xa = np.ascontiguousarray(x, dt)
    gha = np.ascontiguousarray(gh, dt)
    g_out = np.array(g, dtype=dt, copy=True, order="C")
    cnbr = np.ascontiguousarray(ops.cnbr, np.int32)
    gk = np.ascontiguousarray(ops.gk, np.int32)
    face = np.ascontiguousarray(e.face, np.int32)
    mask = np.ascontiguousarray(e.mask, np.uint8)
    intl = np.ascontiguousarray(e.internal, np.uint8)
    bnd = np.ascontiguousarray(e.boundary, np.uint8)
    m = e.mesh
    mC = np.ascontiguousarray(m.C, np.float64)
    mCf = np.ascontiguousarray(m.Cf, np.float64)
    gCf = np.ascontiguousarray(e._gCf, np.float64)
    fn = lib.ell_cell_limited_f32_i32 if dt == np.float32 else lib.ell_cell_limited_f64_i32
    fn(e.nCells, e.S, nComp, float(k_lim), _ptr(xa), _ptr(gha), _ptr(cnbr), _ptr(gk), _ptr(face),
       _ptr(mask), _ptr(intl), _ptr(bnd), _ptr(mC), _ptr(mCf), _ptr(gCf), _ptr(g_out))
    return g_out


def ell_flux_host(ops, v, gh):
    lib = get_lib()
    e = ops.e
    if lib is None or ops.cnbr.dtype != np.int32 or ops.gk.dtype != np.int32:
        return None
    dt = np.dtype(ops.dtype)
    if dt not in (np.float32, np.float64):
        return None
    va = np.ascontiguousarray(v, dt)
    gha = np.ascontiguousarray(gh, dt)
    cnbr = np.ascontiguousarray(ops.cnbr, np.int32)
    gk = np.ascontiguousarray(ops.gk, np.int32)
    mask = np.ascontiguousarray(e.mask, np.uint8)
    bnd = np.ascontiguousarray(e.boundary, np.uint8)
    side = np.ascontiguousarray(e.side, np.int8)
    wown = np.ascontiguousarray(e.wown, dt)
    Sf = np.ascontiguousarray(e.Sf, dt)
    out = np.empty((e.nCells, e.S), dt)
    fn = lib.ell_flux_host_f32_i32 if dt == np.float32 else lib.ell_flux_host_f64_i32
    fn(e.nCells, e.S, _ptr(va), _ptr(gha), _ptr(cnbr), _ptr(gk), _ptr(mask), _ptr(bnd), _ptr(side), _ptr(wown), _ptr(Sf), _ptr(out))
    return out


def amg_handshake(A, core, size, cap, q=4.0, rounds=40):
    lib = get_lib()
    if lib is None:
        return None
    n = A.shape[0]
    indptr = np.ascontiguousarray(A.indptr, np.int32)
    indices = np.ascontiguousarray(A.indices, np.int32)
    data = np.ascontiguousarray(A.data, np.float64)
    cc = np.ascontiguousarray(core, np.int64)
    sz = np.ascontiguousarray(size, np.int64)
    agg = np.empty(n, np.int64)
    nc = lib.amg_handshake_parallel(n, _ptr(indptr), _ptr(indices), _ptr(data), _ptr(cc), _ptr(sz), int(cap), float(q), int(rounds), _ptr(agg))
    return agg, int(nc)


def _copy_and_free(ptr_val, n, dtype):
    if n == 0 or not ptr_val:
        if ptr_val:
            get_lib().native_free(ctypes.c_void_p(ptr_val))
        return np.empty(0, dtype)
    itemsize = np.dtype(dtype).itemsize
    arr = np.empty(n, dtype)
    ctypes.memmove(arr.ctypes.data, ptr_val, n * itemsize)
    get_lib().native_free(ctypes.c_void_p(ptr_val))
    return arr


def amg_galerkin_off(A, agg, nc):
    lib = get_lib()
    if lib is None:
        return None
    n = A.shape[0]
    indptr = np.ascontiguousarray(A.indptr, np.int32)
    indices = np.ascontiguousarray(A.indices, np.int32)
    data = np.ascontiguousarray(A.data, np.float64)
    ag = np.ascontiguousarray(agg, np.int64)
    out_indptr = np.empty(nc + 1, np.int32)
    p_idx = ctypes.c_void_p()
    p_dat = ctypes.c_void_p()
    nnz = lib.amg_galerkin_off_csr(
        n, nc, _ptr(indptr), _ptr(indices), _ptr(data), _ptr(ag), _ptr(out_indptr),
        ctypes.byref(p_idx), ctypes.byref(p_dat),
    )
    out_indices = _copy_and_free(p_idx.value, int(nnz), np.int32)
    out_data = _copy_and_free(p_dat.value, int(nnz), np.float64)
    return out_data, out_indices, out_indptr


def amg_ell_to_csr(nbr, mask, w, core):
    lib = get_lib()
    if lib is None:
        return None
    n, S = nbr.shape
    nb = np.ascontiguousarray(nbr, np.int32)
    mk = np.ascontiguousarray(mask, np.uint8)
    ww = np.ascontiguousarray(w, np.float64)
    cc = np.ascontiguousarray(core, np.int64)
    out_indptr = np.empty(n + 1, np.int32)
    p_idx = ctypes.c_void_p()
    p_dat = ctypes.c_void_p()
    nnz = lib.amg_ell_to_csr(n, S, _ptr(nb), _ptr(mk), _ptr(ww), _ptr(cc), _ptr(out_indptr), ctypes.byref(p_idx), ctypes.byref(p_dat))
    out_indices = _copy_and_free(p_idx.value, int(nnz), np.int32)
    out_data = _copy_and_free(p_dat.value, int(nnz), np.float64)
    return out_data, out_indices, out_indptr


def trace_extract_cols(x2):
    lib = get_lib()
    if lib is None or x2.ndim != 2 or not x2.flags.c_contiguous:
        return None
    N, K = x2.shape
    if x2.dtype == np.float32:
        fn = lib.trace_extract_cols_f32_from_f32
    elif x2.dtype == np.float64:
        fn = lib.trace_extract_cols_f32_from_f64
    elif x2.dtype == np.bool_:
        fn = lib.trace_extract_cols_f32_from_u8
    else:
        return None
    dst = np.empty((K, N), np.float32)
    is_uni = np.empty(K, np.uint8)
    hashes = np.empty((K, 2), np.uint64)
    fn(N, K, _ptr(x2), _ptr(dst), _ptr(is_uni), _ptr(hashes))
    uni_val = dst[:, 0].copy() if N > 0 else np.zeros(K, np.float32)
    return dst, is_uni, uni_val, hashes


def amg_level_build(nbr, mask, agg, w=None, cap=None, owner=None, fmax=None, chip=None, sort_deg=False):
    lib = get_lib()
    if lib is None:
        return None
    n, S = nbr.shape
    if nbr.dtype == np.int32:
        nb = np.ascontiguousarray(nbr, np.int32)
        fn = lib.amg_level_build_i32
    else:
        nb = np.ascontiguousarray(nbr, np.int64)
        fn = lib.amg_level_build_i64
    mk = np.ascontiguousarray(mask, np.uint8)
    ag = np.ascontiguousarray(agg, np.int64)
    nc = int(ag.max()) + 1 if n > 0 else 0
    ww = np.ascontiguousarray(w, np.float64) if w is not None else None
    ow = np.ascontiguousarray(owner, np.int64) if owner is not None else None
    ch = np.ascontiguousarray(chip, np.int64) if chip is not None else None
    agg_out = np.empty(n, np.int64)
    ccnt_out = np.empty(nc, np.int64)
    perm_out = np.empty(nc, np.int64)
    stats = np.empty(9, np.int64)
    ptrs = [ctypes.c_void_p() for _ in range(16)]
    fn(
        n, S, nc,
        _ptr(nb), _ptr(mk), _ptr(ag), _ptr(ww) if ww is not None else ctypes.c_void_p(0),
        -1 if cap is None else int(cap),
        _ptr(ow) if ow is not None else ctypes.c_void_p(0),
        -1 if fmax is None else int(fmax),
        _ptr(ch) if ch is not None else ctypes.c_void_p(0),
        1 if sort_deg else 0,
        _ptr(agg_out), _ptr(ccnt_out), _ptr(perm_out), _ptr(stats),
        *(ctypes.byref(p) for p in ptrs),
    )
    cut, dropped, m_max, Sc, nch, rmax1, n_pairs, total_inner, total_live = (int(x) for x in stats)
    M = _copy_and_free(ptrs[0].value, nc * m_max, np.int64).reshape(nc, m_max)
    Mw = _copy_and_free(ptrs[1].value, nc * m_max, np.float64).reshape(nc, m_max)
    nbr_o = _copy_and_free(ptrs[2].value, nc * Sc, np.int64).reshape(nc, Sc)
    mask_o = _copy_and_free(ptrs[3].value, nc * Sc, np.uint8).view(bool).reshape(nc, Sc)
    cw_o = _copy_and_free(ptrs[4].value, nc * Sc, np.float64).reshape(nc, Sc)
    fb = _copy_and_free(ptrs[5].value, nch + 1, np.int64)
    fcells_off = _copy_and_free(ptrs[6].value, nch + 1, np.int64)
    fcells_flat = _copy_and_free(ptrs[7].value, n_pairs, np.int64)
    flat_off = _copy_and_free(ptrs[8].value, Sc + 1, np.int64)
    flat_rows = _copy_and_free(ptrs[9].value, n_pairs, np.int64)
    flat_lanes = _copy_and_free(ptrs[10].value, n_pairs, np.int64)
    inner_off = _copy_and_free(ptrs[11].value, S + 1, np.int64)
    inner_rows = _copy_and_free(ptrs[12].value, total_inner, np.int64)
    nbuck = nch * rmax1 * S if n_pairs > 0 else 0
    lay_off = _copy_and_free(ptrs[13].value, nbuck + 1, np.int64)
    lay_fl = _copy_and_free(ptrs[14].value, total_live, np.int64)
    lay_rw = _copy_and_free(ptrs[15].value, total_live, np.int64)

    fcells = [fcells_flat[int(fcells_off[c]):int(fcells_off[c + 1])].copy() for c in range(nch)]
    nF = [int(fcells_off[c + 1] - fcells_off[c]) for c in range(nch)]
    flat = [
        (flat_rows[int(flat_off[k]):int(flat_off[k + 1])].copy(),
         flat_lanes[int(flat_off[k]):int(flat_off[k + 1])].copy())
        for k in range(Sc)
    ]
    inner = [
        (s_i, inner_rows[int(inner_off[s_i]):int(inner_off[s_i + 1])].copy())
        for s_i in range(S) if inner_off[s_i + 1] > inner_off[s_i]
    ]
    layers = [[] for _ in range(nch)]
    if n_pairs > 0 and rmax1 > 0:
        lo_list = lay_off.tolist()
        for c_c in range(nch):
            lay = layers[c_c]
            for t_c in range(rmax1):
                g = []
                base_b = (c_c * rmax1 + t_c) * S
                for q_c in range(S):
                    a_c, b_c = lo_list[base_b + q_c], lo_list[base_b + q_c + 1]
                    if b_c > a_c:
                        g.append((q_c, lay_fl[a_c:b_c], lay_rw[a_c:b_c]))
                if g:
                    lay.append(g)
    perm = perm_out if (sort_deg and nc > 1) else None
    return dict(
        nc=nc, cut=cut, dropped=dropped, perm=perm, ccnt=ccnt_out, agg=agg_out,
        M=M, Mw=Mw, S=Sc, nbr=nbr_o, mask=mask_o, cw=cw_o,
        fb=fb, nF=nF, fcells=fcells, flat=flat, inner=inner, layers=layers,
    )


def rcm_group_edges(owner, fo, fn, P):
    lib = get_lib()
    if lib is None:
        return None
    ow = np.ascontiguousarray(owner, np.int64)
    a = np.ascontiguousarray(fo, np.int64)
    b = np.ascontiguousarray(fn, np.int64)
    nC = len(ow)
    nF = len(a)
    cell_start = np.empty(P + 1, np.int64)
    cells_out = np.empty(nC, np.int64)
    edge_start = np.empty(P + 1, np.int64)
    p_ea = ctypes.c_void_p()
    p_eb = ctypes.c_void_p()
    lib.rcm_group_edges(
        nC, nF, P, _ptr(ow), _ptr(a), _ptr(b),
        _ptr(cell_start), _ptr(cells_out), _ptr(edge_start),
        ctypes.byref(p_ea), ctypes.byref(p_eb),
    )
    nE = int(edge_start[P])
    ea = _copy_and_free(p_ea.value, nE, np.int32)
    eb = _copy_and_free(p_eb.value, nE, np.int32)
    return cell_start, cells_out, edge_start, ea, eb


def maps_prep_one(n, parts, own_d, ssp_owns):
    lib = get_lib()
    if lib is None:
        return None
    nparts = len(parts)
    if nparts == 0:
        return [], []
    d_arrs, p_arrs, s_arrs = [], [], []
    d_ptrs = np.empty(nparts, np.uint64)
    p_ptrs = np.empty(nparts, np.uint64)
    s_ptrs = np.empty(nparts, np.uint64)
    d_is64 = np.empty(nparts, np.int32)
    p_is64 = np.empty(nparts, np.int32)
    lens = np.empty(nparts, np.int64)
    for k, (d, p) in enumerate(parts):
        da = np.ascontiguousarray(d, np.int32 if getattr(d, "dtype", None) == np.int32 else np.int64)
        pa = np.ascontiguousarray(p, np.int32 if getattr(p, "dtype", None) == np.int32 else np.int64)
        sa = np.ascontiguousarray(ssp_owns[k], np.int64)
        d_arrs.append(da); p_arrs.append(pa); s_arrs.append(sa)
        d_ptrs[k] = da.ctypes.data
        p_ptrs[k] = pa.ctypes.data
        s_ptrs[k] = sa.ctypes.data
        d_is64[k] = 1 if da.dtype == np.int64 else 0
        p_is64[k] = 1 if pa.dtype == np.int64 else 0
        lens[k] = len(da)
    od = np.ascontiguousarray(own_d, np.int64)
    row_off = np.empty(nparts + 1, np.int64)
    rem_off = np.empty(nparts + 1, np.int64)
    p_e, p_loc, p_se, p_rem = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    lib.maps_prep_one(
        n, nparts, _ptr(d_ptrs), _ptr(d_is64), _ptr(p_ptrs), _ptr(p_is64), _ptr(lens),
        _ptr(od), _ptr(s_ptrs), _ptr(row_off), _ptr(rem_off),
        ctypes.byref(p_e), ctypes.byref(p_loc), ctypes.byref(p_se), ctypes.byref(p_rem),
    )
    tot_r = int(row_off[nparts])
    tot_m = int(rem_off[nparts])
    e_all = _copy_and_free(p_e.value, tot_r, np.int32)
    loc_all = _copy_and_free(p_loc.value, tot_r, np.uint8).view(bool)
    se_all = _copy_and_free(p_se.value, tot_r, np.int32)
    rem_all = _copy_and_free(p_rem.value, tot_m, np.int64)
    rows = []
    rems = []
    for k in range(nparts):
        a, b = int(row_off[k]), int(row_off[k + 1])
        rows.append((k, e_all[a:b], loc_all[a:b], se_all[a:b]))
        ma, mb = int(rem_off[k]), int(rem_off[k + 1])
        rems.append(rem_all[ma:mb] if mb > ma else None)
    return rows, rems


def maps_build_tab_one(n, own_d, lane_d, cores, lanes_cap, rows, ssp_lanes, lookup_ks, lookup_vs):
    lib = get_lib()
    if lib is None:
        return None
    nparts = len(rows)
    od = np.ascontiguousarray(own_d, np.int64)
    ld = np.ascontiguousarray(lane_d, np.int64)
    keep_refs = [od, ld]
    e_ptrs = np.empty(nparts, np.uint64)
    loc_ptrs = np.empty(nparts, np.uint64)
    se_ptrs = np.empty(nparts, np.uint64)
    row_lens = np.empty(nparts, np.int64)
    sl_ptrs = np.empty(nparts, np.uint64)
    lk_ptrs = np.empty(nparts, np.uint64)
    lv_ptrs = np.empty(nparts, np.uint64)
    lk_lens = np.empty(nparts, np.int64)
    for k in range(nparts):
        _, e, loc, se = rows[k]
        ea = np.ascontiguousarray(e, np.int32)
        la = np.ascontiguousarray(loc, np.uint8)
        sa = np.ascontiguousarray(se, np.int32)
        sl = np.ascontiguousarray(ssp_lanes[k], np.int64)
        lk = np.ascontiguousarray(lookup_ks[k], np.int64)
        lv = np.ascontiguousarray(lookup_vs[k], np.int32)
        keep_refs.extend((ea, la, sa, sl, lk, lv))
        e_ptrs[k] = ea.ctypes.data
        loc_ptrs[k] = la.ctypes.data
        se_ptrs[k] = sa.ctypes.data
        row_lens[k] = len(ea)
        sl_ptrs[k] = sl.ctypes.data
        lk_ptrs[k] = lk.ctypes.data
        lv_ptrs[k] = lv.ctypes.data
        lk_lens[k] = len(lk)
    has_cores = 1 if cores is not None else 0
    core_lo, core_hi = (int(cores[0]), int(cores[1])) if cores is not None else (0, 0)
    lcap = -1 if lanes_cap is None else int(lanes_cap)
    counts = np.empty(3, np.int64)
    ptrs = [ctypes.c_void_p() for _ in range(7)]
    lib.maps_build_tab_one(
        n, nparts, _ptr(od), _ptr(ld), has_cores, core_lo, core_hi, lcap,
        _ptr(e_ptrs), _ptr(loc_ptrs), _ptr(se_ptrs), _ptr(row_lens),
        _ptr(sl_ptrs), _ptr(lk_ptrs), _ptr(lv_ptrs), _ptr(lk_lens),
        _ptr(counts), *(ctypes.byref(p) for p in ptrs),
    )
    n_wr, n_z, max_zl = int(counts[0]), int(counts[1]), int(counts[2])
    core_o = _copy_and_free(ptrs[0].value, n_wr, np.int32)
    lane_o = _copy_and_free(ptrs[1].value, n_wr, np.int32)
    kind_o = _copy_and_free(ptrs[2].value, n_wr, np.int8)
    part_o = _copy_and_free(ptrs[3].value, n_wr, np.int16)
    idx_o = _copy_and_free(ptrs[4].value, n_wr, np.int32)
    zc_o = _copy_and_free(ptrs[5].value, n_z, np.int16)
    zl_u32 = _copy_and_free(ptrs[6].value, n_z, np.uint32)
    zl_o = zl_u32.astype(np.uint16) if (n_z == 0 or max_zl < (1 << 16)) else zl_u32
    return dict(core=core_o, lane=lane_o, kind=kind_o, part=part_o, idx=idx_o, zc=zc_o, zl=zl_o, nparts=nparts)


def encode_tables_map(t, cores, XS, wide):
    lib = get_lib()
    if lib is None:
        return None
    P = len(cores)
    co = np.ascontiguousarray(cores, np.int64)
    tc = np.ascontiguousarray(t["core"], np.int32)
    tl = np.ascontiguousarray(t["lane"], np.int32)
    tk = np.ascontiguousarray(t["kind"], np.int8)
    tp = np.ascontiguousarray(t["part"], np.int16)
    ti = np.ascontiguousarray(t["idx"], np.int32)
    tzc = np.ascontiguousarray(t["zc"], np.int16)
    tzl_raw = t["zl"]
    zl_is_u32 = 1 if tzl_raw.dtype == np.uint32 else 0
    tzl = np.ascontiguousarray(tzl_raw, np.uint32 if zl_is_u32 else np.uint16)
    out_off = np.empty(P + 1, np.int64)
    p_buf = ctypes.c_void_p()
    fn = lib.encode_tables_map_i64 if wide else lib.encode_tables_map_u32
    fn(
        len(tc), _ptr(tc), _ptr(tl), _ptr(tk), _ptr(tp), _ptr(ti),
        len(tzc), _ptr(tzc), _ptr(tzl), zl_is_u32,
        int(t["nparts"]), P, _ptr(co), int(XS), _ptr(out_off), ctypes.byref(p_buf),
    )
    dt = np.int64 if wide else np.uint32
    buf = _copy_and_free(p_buf.value, int(out_off[P]), dt)
    return buf, out_off


def encode_tables_assemble(P, nm, L, map_bufs, map_offs, hw_arrs, wide):
    lib = get_lib()
    if lib is None:
        return None
    dt = np.int64 if wide else np.uint32
    tab = np.zeros((P, L), dt)
    mb_p = np.array([b.ctypes.data for b in map_bufs], np.uint64)
    mo_p = np.array([o.ctypes.data for o in map_offs], np.uint64)
    hw_c = [np.ascontiguousarray(h, dt) for h in hw_arrs]
    hw_p = np.array([h.ctypes.data for h in hw_c], np.uint64)
    hw_l = np.array([len(h) for h in hw_c], np.int64)
    fn = lib.encode_tables_assemble_i64 if wide else lib.encode_tables_assemble_u32
    fn(P, nm, L, _ptr(mb_p), _ptr(mo_p), _ptr(hw_p), _ptr(hw_l), _ptr(tab))
    return tab


def encode_stream_tables(
    tab_all, tab_halo_all, halo_dir_all, tab_len_all, nparts, nm, dense_meta,
    d_dsp_cnt, d_ssp_cnt, T, nplans, NH, TSB_BYTES, sort, wide,
):
    lib = get_lib()
    if lib is None:
        return None
    P, L_tab = tab_all.shape
    n_dense = len(dense_meta)
    dt = np.int64 if wide else np.uint32
    ta = np.ascontiguousarray(tab_all, dt)
    th = np.ascontiguousarray(tab_halo_all, np.uint32)
    hd = np.ascontiguousarray(halo_dir_all, np.int32)
    tl = np.ascontiguousarray(tab_len_all, np.int32)
    np_a = np.ascontiguousarray(nparts, np.int32)
    d_orig = np.zeros(max(n_dense, 1), np.int32)
    d_dsh_kind = np.zeros(max(n_dense, 1), np.int32)
    d_dsh_val = np.zeros(max(n_dense, 1), np.int64)
    d_dmin = np.zeros(max(n_dense, 1), np.int64)
    d_ftm = np.zeros(max(n_dense, 1), np.int64)
    d_zw = np.zeros(max(n_dense, 1), np.int64)
    for j, (orig, dsh, dmin, ftm, zw) in enumerate(dense_meta):
        d_orig[j] = int(orig)
        if dsh is None:
            d_dsh_kind[j] = 0
        elif dsh == "zero":
            d_dsh_kind[j] = 1
        else:
            d_dsh_kind[j] = 2
            d_dsh_val[j] = int(dsh)
        d_dmin[j] = int(dmin)
        d_ftm[j] = int(ftm)
        d_zw[j] = int(zw)
    dsp_c = np.ascontiguousarray(d_dsp_cnt, np.int64) if n_dense else np.zeros((1, max(P, 1)), np.int64)
    ssp_c = np.ascontiguousarray(d_ssp_cnt, np.int64) if n_dense else np.zeros((1, max(P, 1)), np.int64)
    L_off = np.empty(P + 1, np.int64)
    B_off = np.empty(P + 1, np.int64)
    halo_off = np.empty(P, np.int64)
    stats = np.empty(5, np.int64)
    p_L = ctypes.c_void_p()
    p_B = ctypes.c_void_p()
    fn = lib.encode_stream_tables_i64 if wide else lib.encode_stream_tables_u32
    rc = fn(
        P, L_tab, nm, n_dense, int(T), int(nplans), int(NH), int(TSB_BYTES),
        1 if sort else 0, 1 if wide else 0,
        _ptr(ta), _ptr(th), _ptr(hd), _ptr(tl), _ptr(np_a),
        _ptr(d_orig), _ptr(d_dsh_kind), _ptr(d_dsh_val), _ptr(d_dmin), _ptr(d_ftm), _ptr(d_zw),
        _ptr(dsp_c), _ptr(ssp_c),
        _ptr(L_off), _ptr(B_off), _ptr(halo_off), _ptr(stats),
        ctypes.byref(p_L), ctypes.byref(p_B),
    )
    if rc != 0:
        return None
    L_flat = _copy_and_free(p_L.value, int(L_off[P]), np.uint32)
    B_flat = _copy_and_free(p_B.value, int(B_off[P]), np.uint32)
    lo = L_off.tolist()
    bo = B_off.tolist()
    l1 = [L_flat[lo[i]:lo[i + 1]] for i in range(P)]
    blob = [B_flat[bo[i]:bo[i + 1]] for i in range(P)]
    return l1, blob, halo_off.tolist(), tuple(int(x) for x in stats)


def chip_arena_scatter_f32(dst, idx, oc, ln, vals, n_tiles):
    lib = get_lib()
    if lib is None or dst.dtype != np.float32 or dst.ndim != 3:
        return False
    if dst.strides[2] != 4 or dst.strides[1] != 1024 * 4 or dst.strides[0] % 4 != 0:
        return False
    va = np.ascontiguousarray(vals, np.float32)
    oca = np.ascontiguousarray(oc, np.int64)
    lna = np.ascontiguousarray(ln, np.int64)
    idxa = np.ascontiguousarray(idx, np.int64) if idx is not None else None
    lib.chip_arena_scatter_f32(
        len(oca), _ptr(idxa) if idxa is not None else ctypes.c_void_p(0),
        _ptr(oca), _ptr(lna), _ptr(va), _ptr(dst), int(n_tiles) * 1024, dst.strides[0] // 4,
    )
    return True


def chip_arena_scatter_bf16(dst, idx, oc, ln, vals_u16, n_tiles):
    lib = get_lib()
    if lib is None or dst.dtype != np.float32 or dst.ndim != 3:
        return False
    if dst.strides[2] != 4 or dst.strides[1] != 1024 * 4 or dst.strides[0] % 2 != 0:
        return False
    va = np.ascontiguousarray(vals_u16, np.uint16)
    oca = np.ascontiguousarray(oc, np.int64)
    lna = np.ascontiguousarray(ln, np.int64)
    idxa = np.ascontiguousarray(idx, np.int64) if idx is not None else None
    lib.chip_arena_scatter_bf16(
        len(oca), _ptr(idxa) if idxa is not None else ctypes.c_void_p(0),
        _ptr(oca), _ptr(lna), _ptr(va), _ptr(dst), int(n_tiles), dst.strides[0] // 2,
    )
    return True


def kfold_batch(C_k, cpages, entries, out_buf):
    lib = get_lib()
    if lib is None or C_k.ndim != 3 or not C_k.flags.c_contiguous or not out_buf.flags.c_contiguous:
        return False
    nP, row_pages, lanes = C_k.shape
    if lanes != 1024:
        return False
    lib.kfold_batch_u32(nP, int(cpages), int(entries), row_pages, _ptr(C_k), _ptr(out_buf), out_buf.shape[1])
    return True


def uniform_pages(arr_f32, cols=None):
    lib = get_lib()
    if lib is None or arr_f32.ndim != 3 or arr_f32.shape[2] != 1024 or not arr_f32.flags.c_contiguous:
        return None
    nP, N_total, _ = arr_f32.shape
    if cols is None:
        n_cols = N_total
        ca = None
    else:
        ca = np.ascontiguousarray(cols, np.int64)
        n_cols = len(ca)
    out = np.empty((nP, n_cols), np.int64)
    if nP == 0 or n_cols == 0:
        return out
    lib.uniform_pages_u32(nP, N_total, n_cols, _ptr(ca) if ca is not None else ctypes.c_void_p(0), _ptr(arr_f32), _ptr(out))
    return out


def map_tile_counts(P, T, c0, contiguous, cores, tab):
    lib = get_lib()
    if lib is None:
        return None
    co = np.ascontiguousarray(cores, np.int64)
    tc = np.ascontiguousarray(tab["core"], np.int32)
    tl = np.ascontiguousarray(tab["lane"], np.int32)
    tk = np.ascontiguousarray(tab["kind"], np.int8)
    tzc = np.ascontiguousarray(tab["zc"], np.int16)
    tzl_raw = tab["zl"]
    zl_is_u32 = 1 if tzl_raw.dtype == np.uint32 else 0
    tzl = np.ascontiguousarray(tzl_raw, np.uint32 if zl_is_u32 else np.uint16)
    lc = np.empty((P, T), np.int32)
    hc = np.empty((P, T), np.int32)
    zc = np.empty((P, T), np.int32)
    lib.map_tile_counts(
        P, T, int(c0), 1 if contiguous else 0, _ptr(co),
        len(tc), _ptr(tc), _ptr(tl), _ptr(tk),
        len(tzc), _ptr(tzc), _ptr(tzl), zl_is_u32,
        _ptr(lc), _ptr(hc), _ptr(zc),
    )
    return lc, hc, zc


def used_pages_4k(b_u8):
    lib = get_lib()
    if lib is None or not b_u8.flags.c_contiguous:
        return None
    nbytes = b_u8.nbytes
    n_pages = (nbytes + 4095) // 4096
    out = np.empty(n_pages, np.uint8)
    if n_pages:
        lib.used_pages_4k(_ptr(b_u8), nbytes, _ptr(out))
    return out.view(bool)

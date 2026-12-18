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

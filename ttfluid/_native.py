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
        _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_INT, _C_VP, _C_VP,
        ctypes.POINTER(_C_VP), ctypes.POINTER(_C_VP),
    ]
    lib.amg_ell_to_csr.restype = _C_I64
    lib.native_free.argtypes = [_C_VP]
    lib.native_copy_and_free.argtypes = [_C_VP, _C_VP, _C_I64]
    lib.hash128_bytes.argtypes = [_C_VP, _C_I64, _C_VP]
    for fn in (lib.trace_check_uni_strided_f32, lib.trace_check_uni_strided_f64, lib.trace_check_uni_strided_u8):
        fn.argtypes = [_C_I64, _C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP]
    for fn in (lib.trace_extract_cols_strided_f32, lib.trace_extract_cols_strided_f64, lib.trace_extract_cols_strided_u8):
        fn.argtypes = [_C_I64, _C_I64, _C_I64, _C_I64, _C_VP, _C_I64, _C_VP, _C_VP, _C_VP]
    lib.trace_const_scan_f32.argtypes = [_C_VP, _C_I64, _C_VP]
    lib.trace_const_scan_f32.restype = _C_INT
    lib.bytes_equal.argtypes = [_C_VP, _C_VP, _C_I64]
    lib.bytes_equal.restype = _C_INT
    _PV = ctypes.POINTER(_C_VP)
    for fn in (lib.amg_level_build_i32, lib.amg_level_build_i64):
        fn.argtypes = [
            _C_I64, _C_I64, _C_I64,
            _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_INT,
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
    lib.write_sparse_npy.argtypes = [_C_INT, _C_VP, _C_I64, _C_VP, _C_I64, _C_VP, _C_I64]
    lib.write_sparse_npy.restype = _C_INT
    lib.deadpass_analyze_cores.argtypes = [
        _C_I64, _C_I64, _C_I64, _C_I64, _C_I64, _C_I64, _C_I64,
        _C_VP, _C_I64, _C_VP,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        _C_I64, _C_VP, _C_I64, _C_VP,
    ]
    lib.box_rank_native.argtypes = [
        _C_I64, _C_I64, _C_I64, _C_I64, _C_INT,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
    ]
    lib.sliced_lanes_native.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.layout_cell_cnt.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP]
    lib.layout_space_lanes.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.split_gather_mode.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_VP]
    lib.wall_point_cell_rank.argtypes = [
        _C_I64, _C_I64, _C_I64, _C_I64, _C_I64,
        _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
    ]
    lib.group_fmin_f64.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP]
    lib.chip_arena_count_in_range.argtypes = [_C_I64, _C_I64, _C_I64, _C_VP]
    lib.chip_arena_count_in_range.restype = _C_I64
    lib.chip_arena_group_by_core.argtypes = [_C_I64, _C_I64, _C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    lib.chip_arena_scatter_f32_cores.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_I64]
    lib.chip_arena_scatter_bf16_cores.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_I64, _C_I64]
    lib.bf16_bits_finite_f32.argtypes = [_C_VP, _C_I64, _C_VP]
    lib.bf16_bits_finite_f32.restype = _C_INT
    for fn in (lib.ops_sf_nb_f32, lib.ops_sf_nb_f64):
        fn.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    for fn in (lib.ops_sf_sum_f32, lib.ops_sf_sum_f64):
        fn.argtypes = [_C_I64, _C_I64, _C_VP, _C_VP, _C_VP]
        fn.restype = _C_F64
    for fn in (lib.ops_corr_weighted_f32, lib.ops_corr_weighted_f64):
        fn.argtypes = [_C_I64, _C_INT, _C_INT, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP]
    for fn in (lib.ops_mask_scale_f32, lib.ops_mask_scale_f64):
        fn.argtypes = [_C_I64, _C_VP, _C_VP, _C_VP, _C_VP]
    for fn in (lib.ops_wself_wnbr_f32, lib.ops_wself_wnbr_f64):
        fn.argtypes = [_C_I64, _C_INT, _C_VP, _C_VP, _C_VP]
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
        # Avoid libgomp active spin-wait starving serial Python phases or co-tenant host jobs.
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("GOMP_SPINCOUNT", "0")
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
    lib = get_lib()
    if n == 0 or not ptr_val:
        if ptr_val:
            lib.native_free(ctypes.c_void_p(ptr_val))
        return np.empty(0, dtype)
    itemsize = np.dtype(dtype).itemsize
    arr = np.empty(n, dtype)
    lib.native_copy_and_free(_ptr(arr), ctypes.c_void_p(ptr_val), n * itemsize)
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
    cc = np.ascontiguousarray(core, np.int64)
    if isinstance(w, tuple):
        ms_raw, dc_raw = w
        if ms_raw.dtype == np.float32 and dc_raw.dtype == np.float32:
            ms = np.ascontiguousarray(ms_raw, np.float32)
            dc = np.ascontiguousarray(dc_raw, np.float32)
            w_is_f32 = 1
        else:
            ms = np.ascontiguousarray(ms_raw, np.float64)
            dc = np.ascontiguousarray(dc_raw, np.float64)
            w_is_f32 = 0
        ww = None
    else:
        ww = np.ascontiguousarray(w, np.float64)
        ms = dc = None
        w_is_f32 = 0
    out_indptr = np.empty(n + 1, np.int32)
    p_idx = ctypes.c_void_p()
    p_dat = ctypes.c_void_p()
    nnz = lib.amg_ell_to_csr(
        n, S, _ptr(nb), _ptr(mk),
        _ptr(ww) if ww is not None else ctypes.c_void_p(0),
        _ptr(ms) if ms is not None else ctypes.c_void_p(0),
        _ptr(dc) if dc is not None else ctypes.c_void_p(0),
        w_is_f32, _ptr(cc), _ptr(out_indptr), ctypes.byref(p_idx), ctypes.byref(p_dat),
    )
    out_indices = _copy_and_free(p_idx.value, int(nnz), np.int32)
    out_data = _copy_and_free(p_dat.value, int(nnz), np.float64)
    return out_data, out_indices, out_indptr


def trace_extract_cols(x2):
    lib = get_lib()
    if lib is None or x2.ndim != 2:
        return None
    itemsize = x2.dtype.itemsize
    st0, st1 = x2.strides
    if st0 % itemsize != 0 or st1 % itemsize != 0:
        return None
    s0, s1 = st0 // itemsize, st1 // itemsize
    N, K = x2.shape
    if x2.dtype == np.float32:
        fn_uni = lib.trace_check_uni_strided_f32
        fn_ext = lib.trace_extract_cols_strided_f32
    elif x2.dtype == np.float64:
        fn_uni = lib.trace_check_uni_strided_f64
        fn_ext = lib.trace_extract_cols_strided_f64
    elif x2.dtype == np.bool_:
        fn_uni = lib.trace_check_uni_strided_u8
        fn_ext = lib.trace_extract_cols_strided_u8
    else:
        return None
    is_uni = np.empty(K, np.uint8)
    uni_val = np.empty(K, np.float32)
    fn_uni(N, K, s0, s1, _ptr(x2), _ptr(is_uni), _ptr(uni_val))
    cols = [None] * K
    hashes = np.zeros((K, 2), np.uint64)
    nu_idx = [k for k in range(K) if not is_uni[k]]
    n_nu = len(nu_idx)
    if n_nu > 0 and N > 0:
        nu_cols = np.array(nu_idx, np.int64)
        nu_arrs = [np.empty(N, np.float32) for _ in range(n_nu)]
        nu_ptrs = (ctypes.c_void_p * n_nu)(*(a.ctypes.data for a in nu_arrs))
        nu_hashes = np.empty((n_nu, 2), np.uint64)
        fn_ext(N, K, s0, s1, _ptr(x2), n_nu, _ptr(nu_cols), nu_ptrs, _ptr(nu_hashes))
        for j, k in enumerate(nu_idx):
            cols[k] = nu_arrs[j]
            hashes[k] = nu_hashes[j]
    return cols, is_uni, uni_val, hashes


def trace_const_scan(v):
    lib = get_lib()
    if lib is None or v.dtype != np.float32 or not v.flags.c_contiguous:
        return None
    h = np.empty(2, np.uint64)
    uni = lib.trace_const_scan_f32(_ptr(v), v.size, _ptr(h))
    return bool(uni), h.tobytes()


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
    if isinstance(w, tuple):
        ms_raw, dc_raw = w
        if ms_raw.dtype == np.float32 and dc_raw.dtype == np.float32:
            ms = np.ascontiguousarray(ms_raw, np.float32)
            dc = np.ascontiguousarray(dc_raw, np.float32)
            w_is_f32 = 1
        else:
            ms = np.ascontiguousarray(ms_raw, np.float64)
            dc = np.ascontiguousarray(dc_raw, np.float64)
            w_is_f32 = 0
        ww = None
    else:
        ww = np.ascontiguousarray(w, np.float64) if w is not None else None
        ms = dc = None
        w_is_f32 = 0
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
        _ptr(ms) if ms is not None else ctypes.c_void_p(0),
        _ptr(dc) if dc is not None else ctypes.c_void_p(0),
        w_is_f32,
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


def chip_arena_group_by_core(own, lane, c0, nP):
    lib = get_lib()
    if lib is None or nP <= 0:
        return None
    oa = np.ascontiguousarray(own, np.int64)
    la = np.ascontiguousarray(lane, np.int64)
    n_tot = len(oa)
    n_sel = int(lib.chip_arena_count_in_range(n_tot, int(c0), int(nP), _ptr(oa)))
    core_off = np.empty(int(nP) + 1, np.int64)
    out_idx = np.empty(n_sel, np.int64)
    out_ln = np.empty(n_sel, np.int64)
    lib.chip_arena_group_by_core(
        n_tot, int(c0), int(nP), _ptr(oa), _ptr(la), _ptr(core_off), _ptr(out_idx), _ptr(out_ln),
    )
    return core_off, out_idx, out_ln


def chip_arena_scatter_f32_cores(dst, core_off, idx, ln, vals, n_tiles):
    lib = get_lib()
    if lib is None or dst.dtype != np.float32 or dst.ndim != 3:
        return False
    if dst.strides[2] != 4 or dst.strides[1] != 1024 * 4 or dst.strides[0] % 4 != 0:
        return False
    va = np.ascontiguousarray(vals, np.float32)
    lib.chip_arena_scatter_f32_cores(
        len(core_off) - 1, _ptr(core_off), _ptr(idx), _ptr(ln), _ptr(va), _ptr(dst),
        int(n_tiles) * 1024, dst.strides[0] // 4,
    )
    return True


def chip_arena_scatter_bf16_cores(dst, core_off, idx, ln, vals_u16, n_tiles):
    lib = get_lib()
    if lib is None or dst.dtype != np.float32 or dst.ndim != 3:
        return False
    if dst.strides[2] != 4 or dst.strides[1] != 1024 * 4 or dst.strides[0] % 2 != 0:
        return False
    va = np.ascontiguousarray(vals_u16, np.uint16)
    lib.chip_arena_scatter_bf16_cores(
        len(core_off) - 1, _ptr(core_off), _ptr(idx), _ptr(ln), _ptr(va), _ptr(dst),
        int(n_tiles), dst.strides[0] // 2,
    )
    return True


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


def write_sparse_npy(fd, head_bytes, b_u8, used_bool):
    lib = get_lib()
    if lib is None or not b_u8.flags.c_contiguous:
        return False
    hb = np.frombuffer(head_bytes, dtype=np.uint8)
    ub = np.ascontiguousarray(used_bool, dtype=np.uint8)
    rc = lib.write_sparse_npy(
        int(fd), _ptr(hb), len(hb),
        _ptr(b_u8) if b_u8.nbytes else ctypes.c_void_p(0), int(b_u8.nbytes),
        _ptr(ub) if ub.size else ctypes.c_void_p(0), int(ub.size),
    )
    return rc == 0


_DP_BIN_OP = {"add": 0, "sub": 1, "mul": 2, "max": 3, "min": 4}
_DP_TRI_OP = {"where": 0, "mad": 1, "msb": 2}
_DP_UN_OP = {"neg": 0, "abs": 1, "gtz": 2, "gez": 3, "ltz": 4, "lez": 5, "eqz": 6, "nez": 7}
_DP_FOLD_BIT = 1 << 32


def _dp_flatten_comp(comp, dense_gather_j):
    key = frozenset(dense_gather_j)
    cache = comp.setdefault("_native_flat", {})
    hit = cache.get(key)
    if hit is not None:
        return hit

    used_mids = sorted(comp["gather_mids"] | comp["ldr_zero_mids"])
    mid_to_idx = {mid: i for i, mid in enumerate(used_mids)}
    is_written = np.asarray(comp["is_written"], np.uint8)
    state_locs = np.asarray(comp["state_locs"], np.int32)
    outer_end = comp["outer_end"]

    aop_list = []
    flush_list = []
    pinfo_list = []
    red_list = []
    bscal_list = []
    blk_list = []
    uop_list = []
    st_list = []

    for j, op_t, fb, fa, is_ex, in_outer in comp["active_ops"]:
        fb_off = len(flush_list)
        if fb:
            flush_list.extend(fb)
        fb_len = len(flush_list) - fb_off
        fa_off = len(flush_list)
        if fa:
            flush_list.extend(fa)
        fa_len = len(flush_list) - fa_off

        flags = (1 if is_ex else 0) | (2 if in_outer else 0) | (4 if j == outer_end else 0)
        kind_s = op_t[0]
        p0 = p1 = p2 = p3 = p4 = sub_off = sub_len = 0
        if kind_s == "nop":
            kind = 0
        elif kind_s == "fetch":
            kind = 1
            _, p0, p1, p2, p3 = op_t
        elif kind_s == "gather":
            kind = 2
            _, dst_lb, sz, mid, p_info, mode, dst_vs = op_t
            if j in dense_gather_j:
                flags |= 16
            p0, p1, p2, p3, p4 = dst_lb, sz, mid_to_idx[mid], mode, dst_vs
            sub_off = len(pinfo_list) // 3
            for pk, pb, psz in p_info:
                pinfo_list.extend((pk, pb, psz))
            sub_len = (len(pinfo_list) // 3) - sub_off
        elif kind_s == "halo":
            kind = 3
            _, p0, p1 = op_t
        elif kind_s == "red":
            kind = 4
            sub_off = len(red_list) // 2
            for pl, fl in op_t[1]:
                red_list.extend((pl, fl))
            sub_len = (len(red_list) // 2) - sub_off
        elif kind_s == "read1":
            kind = 5
            p0 = op_t[1]
        elif kind_s == "bscal":
            kind = 6
            _, reads, writes = op_t
            sub_off = len(bscal_list)
            bscal_list.extend(reads)
            sub_len = len(bscal_list) - sub_off
            p0 = len(bscal_list)
            bscal_list.extend(writes)
            p1 = len(bscal_list) - p0
        elif kind_s == "blk_run":
            kind = 7
            _, t0, t1, eligible, t_blks, pid_base = op_t
            if eligible:
                flags |= 8
            p0, p1, p2 = t0, t1, pid_base
            # c_blks is identical across all t in t_blks; read from t_blks[0][3]
            sub_off = len(blk_list) // 4
            if t_blks:
                for cu, cs, _ in t_blks[0][3]:
                    u_off = len(uop_list) // 10
                    for u in cu:
                        uk_s = u[0]
                        if uk_s == "ld":
                            _, sl, lb, iv, nar = u
                            uop_list.extend((0, 0, sl, lb, 1 if iv else 0, 1 if nar else 0, 0, 0, 0, 0))
                        elif uk_s == "op":
                            _, nm, dst_s, arg_slots = u
                            if len(arg_slots) == 2:
                                uop_list.extend((1, _DP_BIN_OP.get(nm, 5), dst_s, arg_slots[0], arg_slots[1], 0, 0, 0, 0, 0))
                            else:
                                uop_list.extend((2, _DP_TRI_OP.get(nm, 3), dst_s, arg_slots[0], arg_slots[1], arg_slots[2], 0, 0, 0, 0))
                        elif uk_s == "ldr":
                            _, sl, s_kind, s_base, s_sz, s_nar, sh, mid, p_info = u
                            pi_off = len(pinfo_list) // 3
                            for pk, pb, psz in p_info:
                                pinfo_list.extend((pk, pb, psz))
                            pi_len = (len(pinfo_list) // 3) - pi_off
                            m_idx = mid_to_idx.get(mid, -1) if mid is not None else -1
                            uop_list.extend((3, pi_len, sl, s_kind, s_base, s_sz, 1 if s_nar else 0, sh, m_idx, pi_off))
                        elif uk_s == "fill":
                            _, sl, bits = u
                            bits_i32 = int(np.uint32(bits).view(np.int32))
                            uop_list.extend((4, 0, sl, bits_i32, 0, 0, 0, 0, 0, 0))
                        elif uk_s == "cpd":
                            _, s0, s1 = u
                            uop_list.extend((5, 0, s0, s1, 0, 0, 0, 0, 0, 0))
                        elif uk_s == "un":
                            _, nm, dst_s = u
                            uop_list.extend((6, _DP_UN_OP.get(nm, 8), dst_s, 0, 0, 0, 0, 0, 0, 0))
                        elif uk_s == "fold":
                            _, dst_s = u
                            uop_list.extend((7, 0, dst_s, 0, 0, 0, 0, 0, 0, 0))
                        elif uk_s == "rvf":
                            _, sl, lb = u
                            uop_list.extend((8, 0, sl, lb, 0, 0, 0, 0, 0, 0))
                        elif uk_s == "lds":
                            _, sl, lb, iv, sh, ssz = u
                            uop_list.extend((9, 0, sl, lb, 1 if iv else 0, sh, ssz, 0, 0, 0))
                        elif uk_s == "anchor":
                            _, sl = u
                            uop_list.extend((10, 0, sl, 0, 0, 0, 0, 0, 0, 0))
                        else:
                            return None
                    u_len = (len(uop_list) // 10) - u_off
                    s_off = len(st_list) // 5
                    for s_slot, lb, iv, nar, vs in cs:
                        st_list.extend((s_slot, lb, 1 if iv else 0, 1 if nar else 0, vs))
                    s_len = (len(st_list) // 5) - s_off
                    blk_list.extend((u_off, u_len, s_off, s_len))
            sub_len = (len(blk_list) // 4) - sub_off
        else:
            return None
        aop_list.extend((kind, flags, fb_off, fb_len, fa_off, fa_len, p0, p1, p2, p3, p4, sub_off, sub_len))

    elig_js = []
    elig_info_list = []
    max_t1 = 0
    for j, (pbase, t0, t1, el) in comp["loop_pid_base"].items():
        if not el:
            continue
        elig_js.append(j)
        elig_info_list.extend((pbase, t0, t1))
        if t1 > max_t1:
            max_t1 = t1
    nw64 = max(1, (max_t1 + 63) // 64)

    flat = dict(
        used_mids=used_mids,
        mid_to_idx=mid_to_idx,
        is_written=np.ascontiguousarray(is_written, np.uint8),
        state_locs=np.ascontiguousarray(state_locs, np.int32),
        n_aops=len(aop_list) // 13,
        aop_data=np.asarray(aop_list, np.int32),
        flush_locs=np.asarray(flush_list, np.int32) if flush_list else np.zeros(1, np.int32),
        pinfo_data=np.asarray(pinfo_list, np.int32) if pinfo_list else np.zeros(1, np.int32),
        red_pairs=np.asarray(red_list, np.int32) if red_list else np.zeros(1, np.int32),
        bscal_locs=np.asarray(bscal_list, np.int32) if bscal_list else np.zeros(1, np.int32),
        blk_data=np.asarray(blk_list, np.int32) if blk_list else np.zeros(1, np.int32),
        uop_data=np.asarray(uop_list, np.int32) if uop_list else np.zeros(1, np.int32),
        st_data=np.asarray(st_list, np.int32) if st_list else np.zeros(1, np.int32),
        elig_js=elig_js,
        elig_info=np.asarray(elig_info_list, np.int32) if elig_info_list else np.zeros(3, np.int32),
        nw64=nw64,
    )
    cache[key] = flat
    return flat


def deadpass_analyze_cores(comp, const_uni, ro_rs, map_counts, dense_mids, dense_gather_j, rs):
    lib = get_lib()
    if lib is None or not rs:
        return None
    flat = _dp_flatten_comp(comp, dense_gather_j)
    if flat is None:
        return None

    n_todo = len(rs)
    T = int(comp["T"])
    nlocs = int(comp["nlocs"])
    n_pids = int(comp["n_pids"])
    used_mids = flat["used_mids"]
    mid_to_idx = flat["mid_to_idx"]
    n_mids = len(used_mids)

    rs_arr = np.asarray(rs, np.int64)
    c_uni = np.ascontiguousarray(const_uni[rs_arr], np.int64)
    n_cuni = c_uni.shape[1]

    ro_off = np.empty(n_todo + 1, np.int64)
    ro_locs = []
    ro_vals = []
    ro_off[0] = 0
    for idx_c, r in enumerate(rs):
        ro_r = ro_rs[r]
        for loc, (b, fld) in ro_r.items():
            ro_locs.append(loc)
            ro_vals.append((b | _DP_FOLD_BIT) if fld else b)
        ro_off[idx_c + 1] = len(ro_locs)
    ro_loc_arr = np.asarray(ro_locs, np.int32) if ro_locs else np.zeros(1, np.int32)
    ro_val_arr = np.asarray(ro_vals, np.int64) if ro_vals else np.zeros(1, np.int64)

    if n_mids > 0:
        mc_lc = np.empty((n_todo, n_mids, T), np.int32)
        mc_hc = np.empty((n_todo, n_mids, T), np.int32)
        mc_zc = np.empty((n_todo, n_mids, T), np.int32)
        for mi, mid in enumerate(used_mids):
            lc, hc, zc = map_counts[mid]
            mc_lc[:, mi, :] = lc[rs_arr, :T]
            mc_hc[:, mi, :] = hc[rs_arr, :T]
            mc_zc[:, mi, :] = zc[rs_arr, :T]
        dm_arr = np.zeros((n_todo, n_mids), np.uint8)
        if dense_mids is not None:
            for idx_c, r in enumerate(rs):
                for mid in dense_mids[r]:
                    mi = mid_to_idx.get(mid)
                    if mi is not None:
                        dm_arr[idx_c, mi] = 1
    else:
        mc_lc = mc_hc = mc_zc = np.zeros((1, 1, 1), np.int32)
        dm_arr = np.zeros((1, 1), np.uint8)

    elig_js = flat["elig_js"]
    n_elig = len(elig_js)
    nw64 = flat["nw64"]
    out_masks = np.empty((n_todo, max(n_elig, 1), nw64), np.uint64)

    lib.deadpass_analyze_cores(
        n_todo, nlocs, T, n_pids, n_cuni, n_mids, flat["n_aops"],
        _ptr(flat["is_written"]), len(flat["state_locs"]), _ptr(flat["state_locs"]),
        _ptr(flat["aop_data"]), _ptr(flat["flush_locs"]), _ptr(flat["pinfo_data"]),
        _ptr(flat["red_pairs"]), _ptr(flat["bscal_locs"]), _ptr(flat["blk_data"]),
        _ptr(flat["uop_data"]), _ptr(flat["st_data"]),
        _ptr(c_uni), _ptr(ro_off), _ptr(ro_loc_arr), _ptr(ro_val_arr),
        _ptr(mc_lc), _ptr(mc_hc), _ptr(mc_zc), _ptr(dm_arr),
        n_elig, _ptr(flat["elig_info"]), nw64, _ptr(out_masks),
    )

    out = []
    if nw64 == 1:
        om_list = out_masks[:, :n_elig, 0].tolist()
        for row in om_list:
            out.append(dict(zip(elig_js, row)))
    else:
        om_list = out_masks[:, :n_elig, :].tolist()
        for row in om_list:
            d = {}
            for j, words in zip(elig_js, row):
                m_val = 0
                for wi, w in enumerate(words):
                    if w:
                        m_val |= int(w) << (64 * wi)
                d[j] = m_val
            out.append(d)
    return out


def box_rank(owner, fo, fn, bc_list, Sf_int, Sf_bc_list, P, per_piece, tie):
    lib = get_lib()
    if lib is None:
        return None
    own = np.ascontiguousarray(owner, np.int64)
    foa = np.ascontiguousarray(fo, np.int64)
    fna = np.ascontiguousarray(fn, np.int64)
    bca = np.ascontiguousarray(np.concatenate(bc_list) if bc_list else np.zeros(0, np.int64), np.int64)
    sfi = np.ascontiguousarray(Sf_int, np.float64)
    sfb = np.ascontiguousarray(np.concatenate(Sf_bc_list) if Sf_bc_list else np.zeros((0, 3), np.float64), np.float64)
    tiea = np.ascontiguousarray(tie, np.int64)
    out = np.empty(len(own), np.int64)
    lib.box_rank_native(
        len(own), len(foa), len(bca), int(P), 1 if per_piece else 0,
        _ptr(own), _ptr(foa), _ptr(fna), _ptr(bca), _ptr(sfi), _ptr(sfb), _ptr(tiea), _ptr(out),
    )
    return out


def sliced_lanes(owner, key_cnt, P, hkey=None, tie=None):
    lib = get_lib()
    if lib is None:
        return None
    own = np.ascontiguousarray(owner, np.int64)
    kc = np.ascontiguousarray(key_cnt, np.int64)
    hk = np.ascontiguousarray(hkey, np.int64) if hkey is not None else None
    ti = np.ascontiguousarray(tie, np.int64) if tie is not None else None
    out = np.empty(len(own), np.int64)
    lib.sliced_lanes_native(
        len(own), int(P), _ptr(own), _ptr(kc),
        _ptr(hk) if hk is not None else ctypes.c_void_p(0),
        _ptr(ti) if ti is not None else ctypes.c_void_p(0),
        _ptr(out),
    )
    return out


def layout_cell_cnt(own, lane, P):
    lib = get_lib()
    if lib is None:
        return None
    oa = np.ascontiguousarray(own, np.int64)
    la = np.ascontiguousarray(lane, np.int64)
    cnt = np.empty(int(P), np.int64)
    lib.layout_cell_cnt(len(oa), int(P), _ptr(oa), _ptr(la), _ptr(cnt))
    return cnt


def layout_space_lanes(own, P, cell_lane_of_sp=None, slot_counts=None):
    lib = get_lib()
    if lib is None:
        return None
    oa = np.ascontiguousarray(own, np.int64)
    cl = np.ascontiguousarray(cell_lane_of_sp, np.int64) if cell_lane_of_sp is not None else None
    sc = np.ascontiguousarray(slot_counts, np.int64) if slot_counts is not None else None
    lane = np.empty(len(oa), np.int64)
    cnt = np.empty(int(P), np.int64)
    lib.layout_space_lanes(
        len(oa), int(P), _ptr(oa),
        _ptr(cl) if cl is not None else ctypes.c_void_p(0),
        _ptr(sc) if sc is not None else ctypes.c_void_p(0),
        _ptr(lane), _ptr(cnt),
    )
    return lane, cnt


def split_gather_mode(tab, part_is_cells, init_ncov):
    lib = get_lib()
    if lib is None:
        return None
    kind = np.ascontiguousarray(tab["kind"], np.int8)
    part = np.ascontiguousarray(tab["part"], np.int16)
    lane = np.ascontiguousarray(tab["lane"], np.int32)
    idx = np.ascontiguousarray(tab["idx"], np.int32)
    pic = np.ascontiguousarray(part_is_cells, np.uint8)
    out = np.empty(4, np.int64)
    lib.split_gather_mode(
        len(kind), len(pic), _ptr(kind), _ptr(part), _ptr(lane), _ptr(idx), _ptr(pic),
        int(init_ncov), _ptr(out),
    )
    best_k, best_sh, best_ncov, nloc_m = (int(x) for x in out)
    best = (best_k, best_sh) if best_k >= 0 else None
    return best, best_ncov, nloc_m


def wall_point_cell_rank(nPts, nC, wpt, offs, flat, owner, neighbour, nI):
    lib = get_lib()
    if lib is None:
        return None
    wa = np.ascontiguousarray(wpt, np.int64)
    oa = np.ascontiguousarray(offs, np.int64)
    fa = np.ascontiguousarray(flat, np.int64)
    ow = np.ascontiguousarray(owner, np.int64)
    nb = np.ascontiguousarray(neighbour, np.int64)
    cr = np.empty(int(nC), np.int64)
    lib.wall_point_cell_rank(
        int(nPts), int(nC), len(oa) - 1, int(nI), len(wa),
        _ptr(wa), _ptr(oa), _ptr(fa), _ptr(ow), _ptr(nb), _ptr(cr),
    )
    return cr


def group_fmin(d, grp, ngrp):
    lib = get_lib()
    if lib is None:
        return None
    da = np.ascontiguousarray(d, np.float64)
    ga = np.ascontiguousarray(grp, np.int64)
    res = np.empty(int(ngrp), np.float64)
    lib.group_fmin_f64(len(da), int(ngrp), _ptr(da), _ptr(ga), _ptr(res))
    return res


def bf16_bits_finite(x):
    """Convert array x to bf16_rne uint16 bits and report whether any entry is non-finite. Returns (u16, nonfinite)."""
    lib = get_lib()
    if lib is None:
        return None
    xf = np.ascontiguousarray(x, np.float32)
    out = np.empty(xf.shape, np.uint16)
    nonfin = int(lib.bf16_bits_finite_f32(_ptr(xf), xf.size, _ptr(out)))
    return out, bool(nonfin)


def ops_sf_nb(internal, boundary, side_pos, wown, Sf, dtype):
    lib = get_lib()
    dt = np.dtype(dtype)
    if lib is None or dt not in (np.float32, np.float64):
        return None
    ia = np.ascontiguousarray(internal, np.uint8)
    ba = np.ascontiguousarray(boundary, np.uint8)
    sa = np.ascontiguousarray(side_pos, np.uint8)
    wa = np.ascontiguousarray(wown, dt)
    sfa = np.ascontiguousarray(Sf, dt)
    out = np.empty(sfa.shape, dt)
    fn = lib.ops_sf_nb_f32 if dt == np.float32 else lib.ops_sf_nb_f64
    fn(ia.size, _ptr(ia), _ptr(ba), _ptr(sa), _ptr(wa), _ptr(sfa), _ptr(out))
    return out


def ops_sf_sum(mask, Sf, dtype):
    lib = get_lib()
    dt = np.dtype(dtype)
    if lib is None or dt not in (np.float32, np.float64):
        return None
    ma = np.ascontiguousarray(mask, np.uint8)
    sfa = np.ascontiguousarray(Sf, dt)
    nCells, S = ma.shape
    out = np.empty((nCells, 3), dt)
    fn = lib.ops_sf_sum_f32 if dt == np.float32 else lib.ops_sf_sum_f64
    max_abs = float(fn(nCells, S, _ptr(ma), _ptr(sfa), _ptr(out)))
    return out, max_abs


def ops_corr_weighted(internal, side_pos, wown, magSf, corr, dtype, use_nb=False, scale_m=False):
    lib = get_lib()
    dt = np.dtype(dtype)
    if lib is None or dt not in (np.float32, np.float64):
        return None
    ia = np.ascontiguousarray(internal, np.uint8)
    sa = np.ascontiguousarray(side_pos, np.uint8)
    wa = np.ascontiguousarray(wown, dt)
    ma = np.ascontiguousarray(magSf, dt) if scale_m else None
    ca = np.ascontiguousarray(corr, dt)
    out = np.empty(ca.shape, dt)
    fn = lib.ops_corr_weighted_f32 if dt == np.float32 else lib.ops_corr_weighted_f64
    fn(ia.size, int(bool(use_nb)), int(bool(scale_m)), _ptr(ia), _ptr(sa), _ptr(wa),
       _ptr(ma) if ma is not None else ctypes.c_void_p(0), _ptr(ca), _ptr(out))
    return out


def ops_mask_scale(mask, a, b, dtype):
    lib = get_lib()
    dt = np.dtype(dtype)
    if lib is None or dt not in (np.float32, np.float64):
        return None
    ma = np.ascontiguousarray(mask, np.uint8)
    aa = np.ascontiguousarray(a, dt)
    ba = np.ascontiguousarray(b, dt) if b is not None else None
    out = np.empty(aa.shape, dt)
    fn = lib.ops_mask_scale_f32 if dt == np.float32 else lib.ops_mask_scale_f64
    fn(ma.size, _ptr(ma), _ptr(aa), _ptr(ba) if ba is not None else ctypes.c_void_p(0), _ptr(out))
    return out


def ops_wself_wnbr(side_pos, wown, dtype, mode=0):
    lib = get_lib()
    dt = np.dtype(dtype)
    if lib is None or dt not in (np.float32, np.float64):
        return None
    sa = np.ascontiguousarray(side_pos, np.uint8)
    wa = np.ascontiguousarray(wown, dt)
    out = np.empty(wa.shape, dt)
    fn = lib.ops_wself_wnbr_f32 if dt == np.float32 else lib.ops_wself_wnbr_f64
    fn(sa.size, int(mode), _ptr(sa), _ptr(wa), _ptr(out))
    return out

"""Whole-pass exact live-tile bitmap analysis and palette packing (--deadpass 1).

Analyzes lowered Machine MIR per core using bitwise-exact rules only (no algebraic zero-annihilation,
no copy/constant store-bypass to live passes). A tile pass (mir_idx, t) of a vector tile loop is marked
dead (bit 0) only when every store it executes is either:
  - a bitwise self-copy (the destination tile already holds the exact same value), or
  - unused by every live consumer (including untaken branches of where(K, a, b) where K is a known
    uniform constant tile, since SFPU where_tile ignores its unselected operand).

Per-core bitmaps are packed into a compact palette + index table stored in one (or more) reserved
arena tiles (Machine.dp_tile, define CFD_DPT), read directly by compute, NCRISC, and BRISC.
"""
import functools
import math
import struct
from collections import defaultdict

import numpy as np

from .machine import DBASE, KBASE, LANES, red_pairs

ZERO_POS = 0x00000000
ZERO_NEG = 0x80000000
ONE_U32 = 0x3F800000


def _is_zero_u32(b):
    return (b & 0x7FFFFFFF) == 0


def _is_subnormal_u32(b):
    return (b & 0x7F800000) == 0 and (b & 0x007FFFFF) != 0


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _u32_f32(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


@functools.lru_cache(maxsize=4096)
def _eval_un_u32(name, b):
    """Exact fp32 unary evaluation on a uniform tile; None if non-finite, subnormal, or unsafe."""
    if _is_subnormal_u32(b):
        return None
    x = _u32_f32(b)
    if math.isnan(x) or math.isinf(x):
        return None
    if name == "neg":
        return b ^ 0x80000000
    if name == "abs":
        return b & 0x7FFFFFFF
    # BH/WH SFPU apply_zero_comp (ckernel_sfpu_comp.h) uses sign-bit SFPSETCC checks where
    # gez(-0.0) == 0.0 and ltz(-0.0) == 1.0, opposite IEEE-754. Never fold zero comparisons on -0.0.
    if b == ZERO_NEG:
        return None
    if name == "gtz":
        return ONE_U32 if x > 0.0 else ZERO_POS
    if name == "gez":
        return ONE_U32 if x >= 0.0 else ZERO_POS
    if name == "ltz":
        return ONE_U32 if x < 0.0 else ZERO_POS
    if name == "lez":
        return ONE_U32 if x <= 0.0 else ZERO_POS
    if name == "eqz":
        return ONE_U32 if x == 0.0 else ZERO_POS
    if name == "nez":
        return ONE_U32 if x != 0.0 else ZERO_POS
    return None


@functools.lru_cache(maxsize=4096)
def _eval_bin_u32(name, ba, bb):
    """Exact fp32 binary evaluation on uniform tiles; skips SFPU-approximated div, subnormals, and -0.0."""
    if _is_subnormal_u32(ba) or _is_subnormal_u32(bb) or ba == ZERO_NEG or bb == ZERO_NEG:
        return None
    xa, xb = _u32_f32(ba), _u32_f32(bb)
    if math.isnan(xa) or math.isnan(xb) or math.isinf(xa) or math.isinf(xb):
        return None
    with np.errstate(all="ignore"):
        fa, fb = np.float32(xa), np.float32(xb)
        if name == "add":
            r = np.float32(fa + fb)
        elif name == "sub":
            r = np.float32(fa - fb)
        elif name == "mul":
            r = np.float32(fa * fb)
        elif name == "max":
            return ba if xa >= xb else bb
        elif name == "min":
            return ba if xa <= xb else bb
        else:
            return None
    if np.isnan(r) or np.isinf(r):
        return None
    rb = int(r.view(np.uint32))
    return None if (_is_subnormal_u32(rb) or rb == ZERO_NEG) else rb


@functools.lru_cache(maxsize=4096)
def _eval_mad_u32(name, ba, bb, bc):
    """Exact fp32 mad (c + a*b) / msb (c - a*b) on uniform tiles (only when FMA and mul+add agree bit-for-bit)."""
    if (_is_subnormal_u32(ba) or _is_subnormal_u32(bb) or _is_subnormal_u32(bc)
            or ba == ZERO_NEG or bb == ZERO_NEG or bc == ZERO_NEG):
        return None
    xa, xb, xc = _u32_f32(ba), _u32_f32(bb), _u32_f32(bc)
    if any(math.isnan(v) or math.isinf(v) for v in (xa, xb, xc)):
        return None
    with np.errstate(all="ignore"):
        fa, fb, fc32 = np.float32(xa), np.float32(xb), np.float32(xc)
        pr = np.float64(fa) * np.float64(fb)
        fc = np.float64(fc32)
        r = np.float32(fc + pr if name == "mad" else fc - pr)
        pr32 = np.float32(fa * fb)
        r2 = np.float32(fc32 + pr32 if name == "mad" else fc32 - pr32)
    if np.isnan(r) or np.isinf(r) or np.isnan(r2) or np.isinf(r2):
        return None
    rb, rb2 = int(r.view(np.uint32)), int(r2.view(np.uint32))
    if rb != rb2 or _is_subnormal_u32(rb) or rb == ZERO_NEG:
        return None
    return rb


@functools.lru_cache(maxsize=4096)
def _eval_fold_u32(b):
    """Exact sum of 1024 identical fp32 lanes (exact for +0.0 and normal values without overflow/subnormal)."""
    if b == ZERO_POS:
        return ZERO_POS
    if b == ZERO_NEG or _is_subnormal_u32(b):
        return None
    x = _u32_f32(b)
    if math.isnan(x) or math.isinf(x):
        return None
    with np.errstate(all="ignore"):
        r = np.float32(np.float32(x) * np.float32(LANES))
    if np.isnan(r) or np.isinf(r):
        return None
    rb = int(r.view(np.uint32))
    return None if _is_subnormal_u32(rb) else rb


# ---- compact per-core DP table encoding / decoding (exact mirror of C++ dp_words / dp_live)

def dp_pack_core(masks, bt_max):
    """Pack a core's list of M int bitmasks into a 1-D uint32 array.

    Layout:
      word 0:       n_pal | (nw << 16) | (is_u16 << 31)
      words 1..:    palette, n_pal * nw uint32 words (little-endian word order per mask)
      remainder:    M indices, uint8 if n_pal <= 256 else uint16, zero-padded to uint32 boundary.
    """
    nw = max(1, (bt_max + 31) // 32)
    assert nw < 16, f"bt_max={bt_max} exceeds 480 tiles"
    pal_map = {}
    pal = []
    idx = []
    for m in masks:
        key = tuple((m >> (32 * w)) & 0xFFFFFFFF for w in range(nw))
        pi = pal_map.get(key)
        if pi is None:
            pi = len(pal)
            pal_map[key] = pi
            pal.append(key)
        idx.append(pi)
    n_pal = len(pal)
    assert n_pal < (1 << 16), f"too many unique live-tile masks on a core: {n_pal}"
    is_u16 = 1 if n_pal > 256 else 0
    hdr = np.uint32(n_pal | (nw << 16) | (is_u16 << 31))
    pal_arr = np.array([w for k in pal for w in k], np.uint32) if n_pal else np.zeros(0, np.uint32)
    idx_arr = np.asarray(idx, np.uint16 if is_u16 else np.uint8)
    raw = idx_arr.tobytes()
    if len(raw) % 4:
        raw += b"\x00" * (4 - len(raw) % 4)
    idx_u32 = np.frombuffer(raw, np.uint32) if raw else np.zeros(0, np.uint32)
    return np.concatenate(([hdr], pal_arr, idx_u32))


def dp_live_core(dp_row, dpid, t):
    """Scalar lookup matching vm_compute/vm_ncrisc/vm_brisc dp_live (1-based dpid)."""
    k = dpid - 1
    hdr = int(dp_row[0])
    n_pal = hdr & 0xFFFF
    nw = (hdr >> 16) & 0x7FFF
    is_u16 = hdr >> 31
    off = 1 + nw * n_pal
    if is_u16:
        w = int(dp_row[off + (k >> 1)])
        pi = (w >> (16 * (k & 1))) & 0xFFFF
    else:
        w = int(dp_row[off + (k >> 2)])
        pi = (w >> (8 * (k & 3))) & 0xFF
    word = int(dp_row[1 + nw * pi + (t >> 5)])
    return bool((word >> (t & 31)) & 1)


def dp_live_vec(dp_rows, dpid, t):
    """Vectorized over all P rows of dp_rows (P, W) uint32 -> bool array (P,)."""
    P = dp_rows.shape[0]
    out = np.empty(P, bool)
    for r in range(P):
        out[r] = dp_live_core(dp_rows[r], dpid, t)
    return out


# ---- MIR helpers

def _unwrap(ins):
    """Unwrap ('range', t0, t1, inner) -> (t0, t1, inner) or (0, None, ins)."""
    if ins[0] == "range":
        return ins[1], ins[2], ins[3]
    return 0, None, ins


def _blks_of(inner):
    if inner[0] == "blk":
        return [inner]
    if inner[0] == "seg":
        return [x for x in inner[1] if x[0] == "blk"]
    return []


def _uniform_pages(arr_f32, cols=None):
    """(P, N, LANES) float32 -> (P, M) int64: uint32 bits if all lanes equal, else -1.
    When `cols` is given (sequence of column indices), inspect only those columns without copying the full 3D slice."""
    from .. import _native
    nat = _native.uniform_pages(arr_f32, cols)
    if nat is not None:
        return nat
    P = arr_f32.shape[0]
    u = arr_f32.view(np.uint32)
    u64 = u.view(np.uint64)
    if cols is None:
        N = arr_f32.shape[1]
        col_list = range(N)
    else:
        col_list = cols
        N = len(cols)
    out = np.full((P, N), -1, np.int64)
    if P == 0 or N == 0:
        return out
    half = LANES // 2
    for idx_c, c in enumerate(col_list):
        u0 = u[:, c, 0]
        cand = (u0 == u[:, c, 1]) & (u0 == u[:, c, -1]) & (u0 == u[:, c, half])
        if not cand.any():
            continue
        if cand.all():
            uc64 = u64[:, c, :]
            ok = (uc64 == uc64[:, :1]).all(axis=1)
            if ok.any():
                out[ok, idx_c] = u0[ok]
        else:
            pi = np.flatnonzero(cand)
            uc64 = u64[pi, c, :]
            ok = (uc64 == uc64[:, :1]).all(axis=1)
            if ok.any():
                out[pi[ok], idx_c] = u0[pi[ok]]
    return out


def _build_map_tile_counts(m, cores, mids=None):
    """Precompute per-map (nl, nh, nz) of shape (P_local, T) int32 for cores."""
    from .. import _native
    P = len(cores)
    T = m.T
    c0 = int(cores[0])
    contiguous = (P == m.P) or np.array_equal(cores, np.arange(c0, c0 + P))
    counts = {}
    for mid, tab in enumerate(m.maps.tab):
        if mids is not None and mid not in mids:
            continue
        nat = _native.map_tile_counts(P, T, c0, contiguous, cores, tab)
        if nat is not None:
            counts[mid] = nat
            continue
        c = tab["core"]
        if not contiguous:
            sel = np.isin(c, cores)
            loc_c = np.searchsorted(cores, c[sel])
            kind = tab["kind"][sel]
            tile = tab["lane"][sel] // LANES
        elif P == m.P:
            loc_c = c
            kind = tab["kind"]
            tile = tab["lane"] // LANES
        else:
            sel = (c >= c0) & (c < c0 + P)
            loc_c = c[sel] - c0
            kind = tab["kind"][sel]
            tile = tab["lane"][sel] // LANES
        lc = np.zeros((P, T), np.int32)
        hc = np.zeros((P, T), np.int32)
        zc = np.zeros((P, T), np.int32)
        if len(loc_c):
            m0 = (kind == 0) & (tile < T)
            if m0.any():
                lc = np.bincount(loc_c[m0] * T + tile[m0], minlength=P * T).reshape(P, T).astype(np.int32)
            m1 = (kind == 1) & (tile < T)
            if m1.any():
                hc = np.bincount(loc_c[m1] * T + tile[m1], minlength=P * T).reshape(P, T).astype(np.int32)
        z_c = tab["zc"]
        if len(z_c):
            if not contiguous:
                zsel = np.isin(z_c, cores)
                zl_c = np.searchsorted(cores, z_c[zsel])
                zt = tab["zl"][zsel] // LANES
            elif P == m.P:
                zl_c = z_c
                zt = tab["zl"] // LANES
            else:
                zsel = (z_c >= c0) & (z_c < c0 + P)
                zl_c = z_c[zsel] - c0
                zt = tab["zl"][zsel] // LANES
            mz = zt < T
            if mz.any():
                zc = np.bincount(zl_c[mz] * T + zt[mz], minlength=P * T).reshape(P, T).astype(np.int32)
        counts[mid] = (lc, hc, zc)
    return counts


def _build_fast_spec(cu, cs):
    """Static summary for a block whose stores are guaranteed fresh-symbolic whenever all dynamic reads are symbolic."""
    if not cs:
        return None
    sym = [None] * 16
    deps = [0] * 16
    reads = []          # list of (lb, iv)
    read_idx = {}
    const_checks = []
    max_t_ldr2 = 1 << 30
    for u in cu:
        uk = u[0]
        if uk == "ld":
            _, sl, lb, iv, nar = u
            key = (lb, iv)
            ri = read_idx.get(key)
            if ri is None:
                ri = len(reads)
                read_idx[key] = ri
                reads.append(key)
            sym[sl] = ("F",) if nar else ("R", ri)
            deps[sl] = 1 << ri
        elif uk == "rvf":
            _, sl, lb = u
            key = (lb, False)
            ri = read_idx.get(key)
            if ri is None:
                ri = len(reads)
                read_idx[key] = ri
                reads.append(key)
            sym[sl] = ("F",)
            deps[sl] = 1 << ri
        elif uk == "ldr":
            _, sl, s_kind, s_base, s_sz, s_nar, sh, mid, p_info = u
            if sh != 0 or mid is not None or p_info or s_nar:
                return None
            if s_kind == 1:
                const_checks.append(s_base)
                sym[sl] = ("F",)
                deps[sl] = 0
            elif s_kind == 2:
                if s_sz < max_t_ldr2:
                    max_t_ldr2 = s_sz
                key = (s_base, True)
                ri = read_idx.get(key)
                if ri is None:
                    ri = len(reads)
                    read_idx[key] = ri
                    reads.append(key)
                sym[sl] = ("R", ri)
                deps[sl] = 1 << ri
            else:
                return None
        elif uk == "fill":
            sym[u[1]] = ("K", u[2])
            deps[u[1]] = 0
        elif uk == "cpd":
            sym[u[2]] = sym[u[1]]
            deps[u[2]] = deps[u[1]]
        elif uk == "anchor":
            sym[u[1]] = ("F",)
            deps[u[1]] = 0
        elif uk == "un" or uk == "fold":
            dst_s = u[2] if uk == "un" else u[1]
            sv = sym[dst_s]
            if sv is None or sv[0] == "K":
                return None
            sym[dst_s] = ("F",)
        elif uk == "op":
            _, nm, dst_s, arg_slots = u
            if len(arg_slots) == 2:
                a0, a1 = arg_slots
                s0, s1 = sym[a0], sym[a1]
                if s0 is None or s1 is None:
                    return None
                deps[dst_s] = deps[a0] | deps[a1]
                if s0[0] == "K" and s1[0] == "K":
                    return None
                if nm == "mul":
                    if s0 == ("K", ONE_U32):
                        sym[dst_s] = s1
                    elif s1 == ("K", ONE_U32):
                        sym[dst_s] = s0
                    else:
                        sym[dst_s] = ("F",)
                elif nm == "sub" and s1 == ("K", ZERO_POS):
                    sym[dst_s] = s0
                elif nm == "max" or nm == "min":
                    if s0[0] == "R" and s1[0] == "R":
                        return None
                    sym[dst_s] = ("F",)
                else:
                    sym[dst_s] = ("F",)
            else:
                a0, a1, a2 = arg_slots
                s0, s1, s2 = sym[a0], sym[a1], sym[a2]
                if s0 is None or s1 is None or s2 is None:
                    return None
                if nm == "where":
                    if s0[0] == "K" and s0[1] != ZERO_NEG:
                        if s0[1] & 0x7FFFFFFF:
                            sym[dst_s] = s1
                            deps[dst_s] = deps[a0] | deps[a1]
                        else:
                            sym[dst_s] = s2
                            deps[dst_s] = deps[a0] | deps[a2]
                    elif s1[0] == "F" or s2[0] == "F" or (s1[0] == "K") != (s2[0] == "K"):
                        sym[dst_s] = ("F",)
                        deps[dst_s] = deps[a0] | deps[a1] | deps[a2]
                    else:
                        return None
                else:
                    if s0[0] == "K" and s1[0] == "K" and s2[0] == "K":
                        return None
                    sym[dst_s] = ("F",)
                    deps[dst_s] = deps[a0] | deps[a1] | deps[a2]
        else:
            return None
    dep_mask = 0
    st_specs = []
    written_in_cs = set()
    for s_slot, lb, iv, nar, vs in cs:
        sv = sym[s_slot]
        if sv is None:
            return None
        dep_mask |= deps[s_slot]
        if nar or sv[0] == "F":
            st_specs.append((0, lb, iv, vs, 0, False))
        elif sv[0] == "R":
            src_lb, src_iv = reads[sv[1]]
            if (src_lb, src_iv) in written_in_cs:
                return None
            st_specs.append((1, lb, iv, vs, src_lb, src_iv))
        elif sv[0] == "K":
            st_specs.append((2, lb, iv, vs, sv[1], False))
        else:
            return None
        written_in_cs.add((lb, iv))
    dep_reads = tuple(reads[ri] for ri in range(len(reads)) if (dep_mask >> ri) & 1)
    return (tuple(reads), dep_reads, tuple(dict.fromkeys(const_checks)), max_t_ldr2, tuple(st_specs))


def _compile_mir(m, skip_mir, skip_gtile, tab_stream):
    """Pre-compile m.mir into fast integer-loc instructions and CFG interval barriers.

    Flat location IDs:
      L1 tile t:   0 <= id < ntiles
      HOME tile t: ntiles <= id < ntiles + hpages
    """
    phys = m.phys
    ntiles = m.ntiles
    hpages = max(m.hpages, 1)
    nlocs = ntiles + hpages
    T = m.T
    narrow_c = getattr(m, "narrow", ())
    narrow_h = getattr(m, "narrow_home", ())
    fetched_from = getattr(m, "fetched_from", {})
    vphys = {**phys, **getattr(m, "ovl", {})}
    # as encode.py vec: a one-tile register may sit in a tile of a vector slot (Machine wplace 3, dedup 2)
    vec_fn = lambda r: T > 1 and r != "__anchor__" and m.is_vec(r) and (phys[r] >= m.nsmall or r in getattr(m, "ovl", ()))

    def loc_base(r):
        p = phys[r]
        if p >= KBASE:
            return None
        return (ntiles + (p - DBASE)) if p >= DBASE else p

    mir = m.mir
    labels = {ins[1]: j for j, ins in enumerate(mir) if ins[0] == "label"}

    # Identify all jumps/branches and classify back-edges (loops) vs forward skips.
    # Outer loop: the widest back-edge (largest back - hdr); all other back-edges are inner loops.
    back_edges = []
    fwd_edges = []
    for j, ins in enumerate(mir):
        if ins[0] == "jump":
            tgt = labels[ins[1]]
            (back_edges if tgt < j else fwd_edges).append((j, tgt))
        elif ins[0] == "jumpif":
            tgt = labels[ins[2]]
            (back_edges if tgt < j else fwd_edges).append((j, tgt))

    outer_edge = max(back_edges, key=lambda e: e[0] - e[1]) if back_edges else None
    outer_hdr = outer_edge[1] if outer_edge else 0
    outer_end = outer_edge[0] if outer_edge else len(mir)
    inner_loops = [(tgt, j) for j, tgt in back_edges if (j, tgt) != outer_edge]
    # Forward skips inside the program; exit jumps (to end of program) still need state_locs live at the jump
    fwd_skips = [(j, tgt) for j, tgt in fwd_edges if tgt < len(mir) - 1]
    exit_jumps = {j for j, tgt in fwd_edges if tgt >= len(mir) - 1}

    # Pre-parse every MIR entry once
    ops = []
    written_all = set()
    writes_at = {}  # j -> set of flat locs written by mir[j]
    loop_entries = {}  # j -> (t0, t1, eligible)
    gather_mids = set()
    ldr_zero_mids = set()
    used_const_ranges = []

    for j, ins in enumerate(mir):
        if j in skip_mir:
            ops.append(("nop",))
            continue
        t0, t1, inner = _unwrap(ins)
        op = inner[0]
        if op in ("blk", "seg"):
            blks = _blks_of(inner)
            bt_full = m.tiles(blks)
            if t1 is None:
                t1 = bt_full
            uops_all = [u for x in blks for u in x[1]]
            lds_r = [u[2] for u in uops_all if u[0] in ("ld", "lds", "rvf")]
            ldr_u = [u for u in uops_all if u[0] == "ldr"]
            sts_r = [r for x in blks for _, r in x[2]]
            is_loop = any(vec_fn(r) for r in lds_r + sts_r) or bool(ldr_u) or t0 > 0
            if not is_loop:
                t0, t1 = 0, 1
            has_pat = any(u[4] is not None for u in ldr_u)
            # Only C_TBEG vector loops (t1 - t0 > 1, not gtile, and tab_stream if patched) get a bitmap
            eligible = (is_loop and (t1 - t0) > 1 and j not in skip_gtile
                        and (tab_stream or not has_pat) and outer_hdr <= j <= outer_end)
            loop_entries[j] = (t0, t1, eligible)

            c_blks = []
            wset = set()
            for x in blks:
                cu = []
                for u in x[1]:
                    uk = u[0]
                    if uk == "ld":
                        r = u[2]
                        if r == "__anchor__":
                            cu.append(("anchor", u[1]))
                        else:
                            cu.append(("ld", u[1], loc_base(r), vec_fn(r), r in narrow_h))
                    elif uk == "rvf":
                        cu.append(("rvf", u[1], loc_base(u[2])))
                    elif uk == "lds":
                        r = u[2]
                        cu.append(("lds", u[1], loc_base(r), vec_fn(r), u[3], m.size(r)))
                    elif uk == "ldr":
                        r, sh, mid, parts = u[2], u[3], u[4], u[5]
                        if r is None:
                            s_kind, s_base, s_sz, s_nar = 0, 0, T, False
                        elif phys[r] >= KBASE:
                            k = fetched_from.get(r)
                            s_kind, s_base, s_sz, s_nar = 1, phys[r] - KBASE, m.size(r), (k in narrow_c)
                        else:
                            s_kind, s_base, s_sz, s_nar = 2, loc_base(r), m.size(r), (r in narrow_h)
                        p_info = []
                        for pr, _ in parts:
                            if pr is None:
                                continue
                            if phys[pr] >= KBASE:
                                p_info.append((1, phys[pr] - KBASE, m.size(pr)))
                            else:
                                p_info.append((2, loc_base(pr), m.size(pr)))
                        cu.append(("ldr", u[1], s_kind, s_base, s_sz, s_nar, sh, mid, tuple(p_info)))
                        if s_kind == 0 and mid is not None:
                            ldr_zero_mids.add(mid)
                        elif s_kind == 1 and sh == 0 and mid is None and not p_info and not s_nar:
                            used_const_ranges.append((s_base + t0, s_base + t1))
                    elif uk == "fill":
                        cu.append(("fill", u[1], _f32_bits(u[2])))
                    elif uk == "cpd":
                        cu.append(("cpd", u[1], u[2]))
                    elif uk == "un":
                        cu.append(("un", u[1], u[2]))
                    elif uk == "fold":
                        cu.append(("fold", u[1]))
                    elif uk == "op":
                        cu.append(("op", u[1], u[2], u[3:]))
                    else:
                        raise NotImplementedError(uk)
                cs = []
                for s_slot, r in x[2]:
                    lb = loc_base(r)
                    iv = vec_fn(r)
                    nar = r in narrow_h
                    cs.append((s_slot, lb, iv, nar, vphys[r]))
                    for t in range(t0, t1):
                        loc = lb + (t if iv else 0)
                        written_all.add(loc)
                        wset.add(loc)
                c_blks.append((tuple(cu), tuple(cs), _build_fast_spec(cu, cs)))
            writes_at[j] = wset
            ops.append(("blk_run", t0, t1, eligible, tuple(c_blks)))
        elif op == "fetch":
            dst_lb = loc_base(ins[1])
            coff = m.coff[fetched_from[ins[1]]]
            sz = m.size(ins[1])
            wset = set(range(dst_lb, dst_lb + sz))
            written_all |= wset
            writes_at[j] = wset
            used_const_ranges.append((coff, coff + sz))
            ops.append(("fetch", dst_lb, coff, sz, vphys[ins[1]]))
        elif op == "gather":
            dst_lb = loc_base(ins[1])
            sz = m.size(ins[1])
            mid = ins[2]
            gather_mids.add(mid)
            mode = ins[4] if len(ins) > 4 else 0
            p_info = []
            for pr, _ in ins[3]:
                if phys[pr] >= KBASE:
                    p_info.append((1, phys[pr] - KBASE, m.size(pr)))
                else:
                    p_info.append((2, loc_base(pr), m.size(pr)))
            wset = set(range(dst_lb, dst_lb + sz))
            written_all |= wset
            writes_at[j] = wset
            ops.append(("gather", dst_lb, sz, mid, tuple(p_info), mode, vphys[ins[1]]))
        elif op == "halo":
            r = ins[2]
            if phys[r] < KBASE:
                ops.append(("halo", loc_base(r), m.size(r)))
            else:
                ops.append(("nop",))
        elif op == "red":
            pl = loc_base(ins[2])
            fl = loc_base(ins[1])
            written_all.add(fl)
            writes_at[j] = {fl}
            ops.append(("red", ((pl, fl),)))
        elif op == "red2":
            pairs = tuple((loc_base(p), loc_base(f)) for f, p in red_pairs(ins)[0])
            wset = {fl for _, fl in pairs}
            written_all |= wset
            writes_at[j] = wset
            ops.append(("red", pairs))
        elif op == "out":
            ops.append(("read1", loc_base(ins[2])))
        elif op == "jumpif":
            ops.append(("read1", loc_base(ins[1])))
        elif op == "bscal":
            reads = tuple(loc_base(u[2]) for u in ins[1] if u[0] == "ld" and u[2] != "__anchor__")
            writes = tuple(loc_base(r) for _, r in ins[2])
            wset = set(writes)
            written_all |= wset
            writes_at[j] = wset
            ops.append(("bscal", reads, writes))
        else:
            ops.append(("nop",))

    # Build CFG barrier sets:
    # - Before entering an inner loop [hdr, back], or at a forward skip [src, tgt]:
    #   flush (mark live + reset) all locations written inside that interval!
    # - After exiting an inner loop (at back + 1) or at join label tgt of a forward skip:
    #   flush (mark live + reset) all locations written inside that interval!
    flush_before = defaultdict(set)
    flush_after = defaultdict(set)
    for hdr, back in inner_loops:
        w = set()
        for k in range(hdr, back + 1):
            w.update(writes_at.get(k, ()))
        flush_before[hdr] |= w
        flush_after[back] |= w
    for src, tgt in fwd_skips:
        w = set()
        for k in range(src, tgt):
            w.update(writes_at.get(k, ()))
        flush_before[src] |= w
        flush_before[tgt] |= w
    # Also mark outer loop entry boundary
    flush_before[outer_hdr] |= written_all

    # State locations (must be live at end of outer loop)
    state_locs = set()
    for _, cr in m.prog.state:
        for r in cr.ravel():
            r2 = m.ren(r)
            if r2 in phys and phys[r2] < KBASE:
                lb = loc_base(r2)
                for t in range(m.size(r2)):
                    state_locs.add(lb + t)

    fb_map = {k: tuple(sorted(v)) for k, v in flush_before.items() if v}
    fa_map = {k: tuple(sorted(v)) for k, v in flush_after.items() if v}
    is_written = [i in written_all for i in range(nlocs)]
    active_ops = []
    n_pids = 0
    loop_pid_base = {}
    max_t_mid = {}
    read_locs = set()
    for j, op_t in enumerate(ops):
        fb = fb_map.get(j)
        fa = fa_map.get(j)
        is_ex = j in exit_jumps
        kind = op_t[0]
        if kind == "blk_run":
            _, t0, t1, eligible, c_blks = op_t
            pid_base = n_pids
            n_pids += t1 - t0
            loop_pid_base[j] = (pid_base, t0, t1, eligible)
            t_blks = []
            for t in range(t0, t1):
                bt = []
                for cu, cs, fs in c_blks:
                    fs_t = None
                    if fs is not None:
                        f_reads, f_dep_reads, f_cc, f_max_t, f_sts = fs
                        if t < f_max_t:
                            cc_g = tuple(s_base + t for s_base in f_cc)
                            rd_locs = tuple(lb + t if iv else lb for lb, iv in f_reads)
                            wr_rd_locs = tuple(loc for loc in rd_locs if loc in written_all)
                            dep_locs = tuple(lb + t if iv else lb for lb, iv in f_dep_reads)
                            sts_t = tuple(
                                (sk, lb + t if iv else lb, vs, (p0 + t if p1 else p0) if sk == 1 else p0)
                                for sk, lb, iv, vs, p0, p1 in f_sts
                            )
                            if not cc_g and len(sts_t) == 1:
                                sk0, dst0, vs0, p00 = sts_t[0]
                                if sk0 == 0 and len(rd_locs) == 1 and len(dep_locs) == 1 and dep_locs[0] == rd_locs[0]:
                                    fs_t = (3, rd_locs[0], rd_locs[0] in written_all, dst0, vs0)
                                elif sk0 == 0 and len(rd_locs) == 2 and len(dep_locs) == 2:
                                    r0, r1 = rd_locs
                                    fs_t = (4, r0, r1, r0 in written_all, r1 in written_all, dst0, vs0)
                                elif sk0 == 1 and len(rd_locs) == 1 and p00 == rd_locs[0]:
                                    fs_t = (5, rd_locs[0], rd_locs[0] in written_all, dst0, vs0)
                                elif sk0 == 2 and not rd_locs:
                                    fs_t = (6, p00, dst0, vs0)
                                elif sk0 == 0:
                                    fs_t = (1, rd_locs, wr_rd_locs, dep_locs, dst0, vs0)
                                else:
                                    fs_t = (2, cc_g, rd_locs, wr_rd_locs, dep_locs, sts_t)
                            else:
                                fs_t = (2, cc_g, rd_locs, wr_rd_locs, dep_locs, sts_t)
                    bt.append((cu, cs, fs_t))
                t_blks.append((t, pid_base + (t - t0), 1 << (pid_base + (t - t0)), tuple(bt)))
            op_t = ("blk_run", t0, t1, eligible, tuple(t_blks), pid_base)
            for cu, _, _ in c_blks:
                for u in cu:
                    uk = u[0]
                    if uk == "ld":
                        if u[3]:
                            read_locs.update(range(u[2] + t0, u[2] + t1))
                        else:
                            read_locs.add(u[2])
                    elif uk == "rvf":
                        read_locs.add(u[2])
                    elif uk == "ldr":
                        if u[2] == 0 and u[7] is not None:
                            mid = u[7]
                            mt = min(t1, T)
                            if mt > max_t_mid.get(mid, 0):
                                max_t_mid[mid] = mt
                        elif u[2] == 2:
                            read_locs.update(range(u[3] + t0, u[3] + min(t1, u[4])))
                        for pk, pb, psz in u[8]:
                            if pk == 2:
                                read_locs.update(range(pb, pb + psz))
        elif kind == "gather":
            mid = op_t[3]
            mt = min(op_t[2], T)
            if mt > max_t_mid.get(mid, 0):
                max_t_mid[mid] = mt
            for pk, pb, psz in op_t[4]:
                if pk == 2:
                    read_locs.update(range(pb, pb + psz))
        elif kind == "halo":
            read_locs.update(range(op_t[1], op_t[1] + op_t[2]))
        elif kind == "red":
            for pl, _ in op_t[1]:
                read_locs.add(pl)
        elif kind == "read1":
            read_locs.add(op_t[1])
        elif kind == "bscal":
            read_locs.update(op_t[1])
        if kind != "nop" or fb or fa or is_ex or j == outer_end:
            active_ops.append((j, op_t, fb, fa, is_ex, outer_hdr <= j <= outer_end))

    return dict(
        ops=ops,
        active_ops=active_ops,
        is_written=is_written,
        n_pids=n_pids,
        loop_pid_base=loop_pid_base,
        max_t_mid=max_t_mid,
        read_locs=read_locs,
        nlocs=nlocs,
        ntiles=ntiles,
        T=T,
        written_all=written_all,
        state_locs=tuple(sorted(state_locs)),
        outer_hdr=outer_hdr,
        outer_end=outer_end,
        flush_before=fb_map,
        flush_after=fa_map,
        exit_jumps=exit_jumps,
        loop_entries=loop_entries,
        gather_mids=gather_mids,
        ldr_zero_mids=ldr_zero_mids,
        used_const_ranges=used_const_ranges,
    )


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NOLOCK = _NoLock()
_JOBS = {}          # token -> analysis inputs, inherited by forked workers instead of pickled
_PAR_MIN = 8        # fewer distinct cores than this run inline: a fork pool costs more than it saves


def _core_job(token, r):
    comp, const_uni, ro_rs, map_counts, dense_mids, dense_gather_j = _JOBS[token]
    mc_r = {mid: (lc[r].tolist(), hc[r].tolist(), zc[r].tolist()) for mid, (lc, hc, zc) in map_counts.items()}
    dm_r = dense_mids[r] if dense_mids is not None else ()
    return _analyze_core(comp, const_uni[r], ro_rs[r], mc_r, dm_r, dense_gather_j)


def _run_cores(job, rs):
    """_analyze_core for cores `rs`, in forked worker processes when there are enough of them.

    The analysis is pure Python, so threads serialize on the GIL; forked workers inherit the inputs
    copy-on-write and return only the small per-loop masks. Results equal the serial loop's."""
    import multiprocessing as mp
    import os
    token = id(job)
    _JOBS[token] = job
    try:
        nw = min(len(rs), os.cpu_count() or 1, 16)
        if len(rs) < _PAR_MIN or nw < 2 or "fork" not in mp.get_all_start_methods():
            return [_core_job(token, r) for r in rs]
        with mp.get_context("fork").Pool(nw) as pool:
            return pool.starmap(_core_job, [(token, r) for r in rs], chunksize=max(1, len(rs) // (4 * nw)))
    finally:
        _JOBS.pop(token, None)


_FOLD_BIT = 1 << 32
_U32_MASK = 0xFFFFFFFF


def _analyze_core(comp, const_uni_r, ro_uni_r, map_counts_r, dense_mids_r, dense_gather_j):
    """Run exact forward symbolic eval + backward pass-liveness on one core.

    Returns dict mir_idx -> live_bitmask (int) for every eligible loop in comp['loop_entries'].
    """
    active_ops = comp.get("active_ops")
    if active_ops is None:
        fb_m = comp["flush_before"]
        fa_m = comp["flush_after"]
        ex_j = comp["exit_jumps"]
        oh, oe = comp["outer_hdr"], comp["outer_end"]
        active_ops = []
        n_pids = 0
        loop_pid_base = {}
        for j, op_t in enumerate(comp["ops"]):
            fb = fb_m.get(j)
            fa = fa_m.get(j)
            is_ex = j in ex_j
            if op_t[0] == "blk_run":
                _, t0, t1, eligible, c_blks = op_t
                pid_base = n_pids
                n_pids += t1 - t0
                loop_pid_base[j] = (pid_base, t0, t1, eligible)
                t_blks = tuple(
                    (t, pid_base + (t - t0), 1 << (pid_base + (t - t0)),
                     tuple((b[0], b[1], None) for b in c_blks))
                    for t in range(t0, t1)
                )
                op_t = ("blk_run", t0, t1, eligible, t_blks, pid_base)
            if op_t[0] != "nop" or fb or fa or is_ex or j == oe:
                active_ops.append((j, op_t, fb, fa, is_ex, oh <= j <= oe))
        is_written = [i in comp["written_all"] for i in range(comp["nlocs"])]
    else:
        is_written = comp["is_written"]
        n_pids = comp["n_pids"]
        loop_pid_base = comp["loop_pid_base"]
    nlocs = comp["nlocs"]
    T = comp["T"]
    outer_end = comp["outer_end"]
    state_locs = comp["state_locs"]
    c_uni = const_uni_r.tolist() if hasattr(const_uni_r, "tolist") else const_uni_r
    n_cuni = len(c_uni)

    # Compact tagged-int value encoding (zero tuple allocations in inner loop):
    #   None:                uninitialized
    #   v < 0:               symbolic ("V", -v)
    #   0 <= v < _FOLD_BIT:  non-folded uniform constant ("K", v, False)
    #   v >= _FOLD_BIT:      folded scalar constant ("K", v & _U32_MASK, True)
    FOLD_BIT = _FOLD_BIT
    U32_MASK = _U32_MASK
    ZPOS = ZERO_POS
    ZNEG = ZERO_NEG
    ONE = ONE_U32
    LANES_ = LANES

    vid = nlocs
    mem_val = [-(i + 1) for i in range(nlocs)]
    mem_def = [0] * nlocs  # 0 = no producer, else single-bit (1 << pid_idx)
    mem_slot = [None] * nlocs
    for loc, (b, fld) in ro_uni_r.items():
        mem_val[loc] = (b | FOLD_BIT) if fld else b

    # Track written_all locations read while mem_def[loc] == 0 inside the outer loop (loop-carried!)
    rbw_outer = set()
    roots = 0
    pass_deps = [0] * n_pids

    Sv = [0] * 16
    Sd = [0] * 16

    for j, op_t, fb, fa, is_ex, in_outer in active_ops:
        if fb:
            for loc in fb:
                d = mem_def[loc]
                if d:
                    roots |= d
                    mem_def[loc] = 0
                vid += 1
                mem_val[loc] = -vid
                mem_slot[loc] = None
        if is_ex:
            for loc in state_locs:
                d = mem_def[loc]
                if d:
                    roots |= d
        kind = op_t[0]

        if kind == "nop":
            pass
        elif kind == "fetch":
            _, dst_lb, coff, sz, dst_vs = op_t
            for t in range(sz):
                g = coff + t
                b = c_uni[g] if g < n_cuni else -1
                if b >= 0:
                    mem_val[dst_lb + t] = b
                else:
                    vid += 1
                    mem_val[dst_lb + t] = -vid
                mem_def[dst_lb + t] = 0
                mem_slot[dst_lb + t] = dst_vs
        elif kind == "gather":
            _, dst_lb, sz, mid, p_info, mode, dst_vs = op_t
            lc, hc, zc = map_counts_r[mid]
            is_d = (j in dense_gather_j) or (mid in dense_mids_r)
            p_done = False
            p_az = True
            p_disjoint = True
            for pk, pb, psz in p_info:
                if pk == 2 and pb < dst_lb + sz and dst_lb < pb + psz:
                    p_disjoint = False
                    break
            for t in range(sz):
                if t < T:
                    nl, nh, nz = lc[t], hc[t], zc[t]
                else:
                    nl = nh = nz = 0
                loc = dst_lb + t
                full_ov = is_d or (nl + nh + nz >= LANES_ and mode == 0)
                if nl + nh + nz == 0 and not full_ov:
                    continue
                pz = True
                if not full_ov:
                    pv = mem_val[loc]
                    pd = mem_def[loc]
                    if in_outer and not pd and is_written[loc]:
                        rbw_outer.add(loc)
                    if pd:
                        roots |= pd
                    if not (pv == ZPOS and mem_slot[loc] == dst_vs):
                        pz = False
                az = pz and (nh == 0) and (mode == 0) and not is_d
                if is_d or nl > 0 or nh > 0:
                    if p_disjoint:
                        if not p_done:
                            p_done = True
                            for p_kind, p_base, p_sz in p_info:
                                if p_kind == 1:
                                    p_az = False
                                else:
                                    for sloc in range(p_base, p_base + p_sz):
                                        sd = mem_def[sloc]
                                        if in_outer and not sd and is_written[sloc]:
                                            rbw_outer.add(sloc)
                                        if sd:
                                            roots |= sd
                                        if mem_val[sloc] != ZPOS:
                                            p_az = False
                        if not p_az:
                            az = False
                    else:
                        for p_kind, p_base, p_sz in p_info:
                            if p_kind == 1:
                                az = False
                            else:
                                for sloc in range(p_base, p_base + p_sz):
                                    sd = mem_def[sloc]
                                    if in_outer and not sd and is_written[sloc]:
                                        rbw_outer.add(sloc)
                                    if sd:
                                        roots |= sd
                                    if mem_val[sloc] != ZPOS:
                                        az = False
                if az:
                    mem_val[loc] = ZPOS
                else:
                    vid += 1
                    mem_val[loc] = -vid
                mem_def[loc] = 0
                mem_slot[loc] = dst_vs
        elif kind == "halo":
            _, sb, ssz = op_t
            for t in range(ssz):
                loc = sb + t
                sd = mem_def[loc]
                if in_outer and not sd and is_written[loc]:
                    rbw_outer.add(loc)
                if sd:
                    roots |= sd
        elif kind == "red":
            for pl, fl in op_t[1]:
                sd = mem_def[pl]
                if in_outer and not sd and is_written[pl]:
                    rbw_outer.add(pl)
                if sd:
                    roots |= sd
                vid += 1
                mem_val[fl] = -vid
                mem_def[fl] = 0
                mem_slot[fl] = None
        elif kind == "read1":
            _, loc = op_t
            sd = mem_def[loc]
            if in_outer and not sd and is_written[loc]:
                rbw_outer.add(loc)
            if sd:
                roots |= sd
        elif kind == "bscal":
            _, reads, writes = op_t
            for loc in reads:
                sd = mem_def[loc]
                if in_outer and not sd and is_written[loc]:
                    rbw_outer.add(loc)
                if sd:
                    roots |= sd
            for loc in writes:
                vid += 1
                mem_val[loc] = -vid
                mem_def[loc] = 0
                mem_slot[loc] = None
        elif kind == "blk_run":
            _, t0, t1, eligible, t_blks, pid_base = op_t
            for t, pid_idx, pid_bit, blks_t in t_blks:
                all_store_deps = 0
                non_noop = 0
                for cu, cs, fs_t in blks_t:
                    if fs_t is not None:
                        fk = fs_t[0]
                        if fk == 4:
                            _, r0, r1, w0, w1, dst_loc, dst_vs = fs_t
                            if mem_val[r0] < 0 and mem_val[r1] < 0:
                                d0 = mem_def[r0]
                                d1 = mem_def[r1]
                                if in_outer:
                                    if w0 and not d0:
                                        rbw_outer.add(r0)
                                    if w1 and not d1:
                                        rbw_outer.add(r1)
                                all_store_deps |= d0 | d1
                                vid += 1
                                mem_val[dst_loc] = -vid
                                mem_def[dst_loc] = pid_bit
                                mem_slot[dst_loc] = dst_vs
                                non_noop += 1
                                continue
                        elif fk == 3:
                            _, r0, w0, dst_loc, dst_vs = fs_t
                            if mem_val[r0] < 0:
                                d0 = mem_def[r0]
                                if in_outer and w0 and not d0:
                                    rbw_outer.add(r0)
                                all_store_deps |= d0
                                vid += 1
                                mem_val[dst_loc] = -vid
                                mem_def[dst_loc] = pid_bit
                                mem_slot[dst_loc] = dst_vs
                                non_noop += 1
                                continue
                        elif fk == 5:
                            _, r0, w0, dst_loc, dst_vs = fs_t
                            v0 = mem_val[r0]
                            if v0 < 0:
                                d0 = mem_def[r0]
                                if in_outer and w0 and not d0:
                                    rbw_outer.add(r0)
                                all_store_deps |= d0
                                if not (mem_slot[dst_loc] == dst_vs and mem_val[dst_loc] == v0):
                                    mem_val[dst_loc] = v0
                                    mem_def[dst_loc] = pid_bit
                                    mem_slot[dst_loc] = dst_vs
                                    non_noop += 1
                                continue
                        elif fk == 6:
                            _, bits0, dst_loc, dst_vs = fs_t
                            if not (mem_slot[dst_loc] == dst_vs and mem_val[dst_loc] == bits0):
                                mem_val[dst_loc] = bits0
                                mem_def[dst_loc] = pid_bit
                                mem_slot[dst_loc] = dst_vs
                                non_noop += 1
                            continue
                        elif fk == 1:
                            _, rd_locs, wr_rd_locs, dep_locs, dst_loc, dst_vs = fs_t
                            ok_fast = True
                            for loc in rd_locs:
                                if mem_val[loc] >= 0:
                                    ok_fast = False
                                    break
                            if ok_fast:
                                if in_outer and wr_rd_locs:
                                    for loc in wr_rd_locs:
                                        if not mem_def[loc]:
                                            rbw_outer.add(loc)
                                for loc in dep_locs:
                                    all_store_deps |= mem_def[loc]
                                vid += 1
                                mem_val[dst_loc] = -vid
                                mem_def[dst_loc] = pid_bit
                                mem_slot[dst_loc] = dst_vs
                                non_noop += 1
                                continue
                        else:
                            _, cc_g, rd_locs, wr_rd_locs, dep_locs, sts_t = fs_t
                            ok_fast = True
                            for g in cc_g:
                                if g < n_cuni and c_uni[g] >= 0:
                                    ok_fast = False
                                    break
                            if ok_fast:
                                for loc in rd_locs:
                                    if mem_val[loc] >= 0:
                                        ok_fast = False
                                        break
                            if ok_fast:
                                if in_outer and wr_rd_locs:
                                    for loc in wr_rd_locs:
                                        if not mem_def[loc]:
                                            rbw_outer.add(loc)
                                for loc in dep_locs:
                                    all_store_deps |= mem_def[loc]
                                for sk, loc, vs, p0 in sts_t:
                                    if sk == 0:
                                        vid += 1
                                        mem_val[loc] = -vid
                                        mem_def[loc] = pid_bit
                                        mem_slot[loc] = vs
                                        non_noop += 1
                                    elif sk == 1:
                                        val = mem_val[p0]
                                        if not (mem_slot[loc] == vs and mem_val[loc] == val):
                                            mem_val[loc] = val
                                            mem_def[loc] = pid_bit
                                            mem_slot[loc] = vs
                                            non_noop += 1
                                    else:
                                        if not (mem_slot[loc] == vs and mem_val[loc] == p0):
                                            mem_val[loc] = p0
                                            mem_def[loc] = pid_bit
                                            mem_slot[loc] = vs
                                            non_noop += 1
                                continue
                    for u in cu:
                        uk = u[0]
                        if uk == "ld":
                            _, sl, lb, iv, nar = u
                            loc = lb + t if iv else lb
                            v = mem_val[loc]
                            d = mem_def[loc]
                            if in_outer and not d and is_written[loc]:
                                rbw_outer.add(loc)
                            if nar:
                                vid += 1
                                v = -vid
                            Sv[sl] = v
                            Sd[sl] = d
                        elif uk == "op":
                            _, nm, dst_s, arg_slots = u
                            if len(arg_slots) == 2:
                                a0, a1 = arg_slots
                                v0, v1 = Sv[a0], Sv[a1]
                                ud = Sd[a0] | Sd[a1]
                                if v0 < 0 and v1 < 0:
                                    if v0 == v1 and (nm == "max" or nm == "min"):
                                        Sv[dst_s] = v0
                                        Sd[dst_s] = ud
                                        continue
                                elif 0 <= v0 < FOLD_BIT and 0 <= v1 < FOLD_BIT:
                                    rb = _eval_bin_u32(nm, v0, v1)
                                    if rb is not None:
                                        Sv[dst_s] = rb
                                        Sd[dst_s] = ud
                                        continue
                                elif nm == "mul":
                                    if v0 == ONE:
                                        Sv[dst_s] = v1
                                        Sd[dst_s] = ud
                                        continue
                                    if v1 == ONE:
                                        Sv[dst_s] = v0
                                        Sd[dst_s] = ud
                                        continue
                                elif nm == "sub":
                                    if v1 == ZPOS:
                                        Sv[dst_s] = v0
                                        Sd[dst_s] = ud
                                        continue
                                vid += 1
                                Sv[dst_s] = -vid
                                Sd[dst_s] = ud
                            else:
                                a0, a1, a2 = arg_slots
                                v0, v1, v2 = Sv[a0], Sv[a1], Sv[a2]
                                if nm == "where":
                                    # BH/WH where_tile<Float32> tests SFPSETCC_MOD1_LREG_EQ0 in INT32 mode: never fold -0.0
                                    if 0 <= v0 < FOLD_BIT and v0 != ZNEG:
                                        if v0 & 0x7FFFFFFF:
                                            Sv[dst_s] = v1
                                            Sd[dst_s] = Sd[a0] | Sd[a1]
                                        else:
                                            Sv[dst_s] = v2
                                            Sd[dst_s] = Sd[a0] | Sd[a2]
                                    elif v1 == v2 and v1 < FOLD_BIT:
                                        Sv[dst_s] = v1
                                        Sd[dst_s] = Sd[a1] | Sd[a2]
                                    else:
                                        vid += 1
                                        Sv[dst_s] = -vid
                                        Sd[dst_s] = Sd[a0] | Sd[a1] | Sd[a2]
                                else:
                                    ud = Sd[a0] | Sd[a1] | Sd[a2]
                                    if 0 <= v0 < FOLD_BIT and 0 <= v1 < FOLD_BIT and 0 <= v2 < FOLD_BIT:
                                        rb = _eval_mad_u32(nm, v0, v1, v2)
                                        if rb is not None:
                                            Sv[dst_s] = rb
                                            Sd[dst_s] = ud
                                            continue
                                    vid += 1
                                    Sv[dst_s] = -vid
                                    Sd[dst_s] = ud
                        elif uk == "ldr":
                            _, sl, s_kind, s_base, s_sz, s_nar, sh, mid, p_info = u
                            plain = (sh == 0 and mid is None and not p_info)
                            if s_kind == 0:
                                nl = nh = 0
                                if mid is not None:
                                    lc, hc, _ = map_counts_r[mid]
                                    if t < T:
                                        nl, nh = lc[t], hc[t]
                                if nl == 0 and nh == 0:
                                    Sv[sl] = ZPOS
                                    Sd[sl] = 0
                                else:
                                    ds = 0
                                    apz = (nh == 0)
                                    for pk, pb, psz in p_info:
                                        if pk == 1:
                                            apz = False
                                        else:
                                            for st_t in range(psz):
                                                sloc = pb + st_t
                                                sv = mem_val[sloc]
                                                sd = mem_def[sloc]
                                                if in_outer and not sd and is_written[sloc]:
                                                    rbw_outer.add(sloc)
                                                if sd:
                                                    ds |= sd
                                                if sv != ZPOS:
                                                    apz = False
                                    if apz:
                                        Sv[sl] = ZPOS
                                    else:
                                        vid += 1
                                        Sv[sl] = -vid
                                    Sd[sl] = ds
                            elif s_kind == 1:
                                g = s_base + t
                                b = c_uni[g] if (plain and not s_nar and g < n_cuni) else -1
                                if b >= 0:
                                    Sv[sl] = b
                                    Sd[sl] = 0
                                else:
                                    ds = 0
                                    for pk, pb, psz in p_info:
                                        if pk == 2:
                                            for st_t in range(psz):
                                                sloc = pb + st_t
                                                sd = mem_def[sloc]
                                                if in_outer and not sd and is_written[sloc]:
                                                    rbw_outer.add(sloc)
                                                if sd:
                                                    ds |= sd
                                    vid += 1
                                    Sv[sl] = -vid
                                    Sd[sl] = ds
                            else:
                                if plain and not s_nar and t < s_sz:
                                    sloc = s_base + t
                                    v = mem_val[sloc]
                                    d = mem_def[sloc]
                                    if in_outer and not d and is_written[sloc]:
                                        rbw_outer.add(sloc)
                                    Sv[sl] = v
                                    Sd[sl] = d
                                else:
                                    ds = 0
                                    lo_t = (t * LANES_ + sh) // LANES_
                                    hi_t = ((t + 1) * LANES_ + sh - 1) // LANES_
                                    for tt in range(max(0, lo_t), min(s_sz, hi_t + 1)):
                                        sloc = s_base + tt
                                        d = mem_def[sloc]
                                        if in_outer and not d and is_written[sloc]:
                                            rbw_outer.add(sloc)
                                        if d:
                                            ds |= d
                                    for pk, pb, psz in p_info:
                                        if pk == 2:
                                            for st_t in range(psz):
                                                sloc = pb + st_t
                                                sd = mem_def[sloc]
                                                if in_outer and not sd and is_written[sloc]:
                                                    rbw_outer.add(sloc)
                                                if sd:
                                                    ds |= sd
                                    vid += 1
                                    Sv[sl] = -vid
                                    Sd[sl] = ds
                        elif uk == "fill":
                            Sv[u[1]] = u[2]
                            Sd[u[1]] = 0
                        elif uk == "cpd":
                            Sv[u[2]] = Sv[u[1]]
                            Sd[u[2]] = Sd[u[1]]
                        elif uk == "un":
                            dst_s = u[2]
                            v = Sv[dst_s]
                            if v >= 0:
                                rb = _eval_un_u32(u[1], v & U32_MASK)
                                if rb is not None:
                                    Sv[dst_s] = (rb | FOLD_BIT) if v >= FOLD_BIT else rb
                                    continue
                            vid += 1
                            Sv[dst_s] = -vid
                        elif uk == "fold":
                            dst_s = u[1]
                            v = Sv[dst_s]
                            if 0 <= v < FOLD_BIT:
                                rb = _eval_fold_u32(v)
                                if rb is not None:
                                    Sv[dst_s] = rb | FOLD_BIT
                                    continue
                            vid += 1
                            Sv[dst_s] = -vid
                        elif uk == "rvf":
                            _, sl, lb = u
                            v = mem_val[lb]
                            d = mem_def[lb]
                            if in_outer and not d and is_written[lb]:
                                rbw_outer.add(lb)
                            if v >= 0:
                                Sv[sl] = v & U32_MASK
                            else:
                                vid += 1
                                Sv[sl] = -vid
                            Sd[sl] = d
                        elif uk == "lds":
                            _, sl, lb, iv, sh, ssz = u
                            lo_t = (t * LANES_ + sh) // LANES_
                            hi_t = ((t + 1) * LANES_ + sh - 1) // LANES_
                            ds = 0
                            same_k = (lo_t >= 0 and hi_t < ssz)
                            kv = None
                            for tt in range(max(0, lo_t), min(ssz, hi_t + 1)):
                                sloc = lb + tt if iv else lb
                                v = mem_val[sloc]
                                d = mem_def[sloc]
                                if in_outer and not d and is_written[sloc]:
                                    rbw_outer.add(sloc)
                                if d:
                                    ds |= d
                                if same_k and 0 <= v < FOLD_BIT:
                                    if kv is None:
                                        kv = v
                                    elif kv != v:
                                        same_k = False
                                else:
                                    same_k = False
                            if same_k and kv is not None:
                                Sv[sl] = kv
                            else:
                                vid += 1
                                Sv[sl] = -vid
                            Sd[sl] = ds
                        elif uk == "anchor":
                            vid += 1
                            Sv[u[1]] = -vid
                            Sd[u[1]] = 0

                    for s_slot, lb, iv, nar, vs in cs:
                        loc = lb + t if iv else lb
                        val = Sv[s_slot]
                        all_store_deps |= Sd[s_slot]
                        if nar:
                            vid += 1
                            val = -vid
                        if not (not nar and mem_slot[loc] == vs and val == mem_val[loc] and val < FOLD_BIT):
                            non_noop += 1
                            # Update mem immediately so subsequent blocks in the same seg see it
                            mem_val[loc] = val
                            mem_def[loc] = pid_bit
                            mem_slot[loc] = vs

                if non_noop > 0 or not eligible:
                    # Soundness: if ANY store makes pid live (or pid is ineligible for skipping),
                    # hardware executes ALL stores of pid, so keep all_store_deps (incl. noop stores' inputs!).
                    pass_deps[pid_idx] = all_store_deps
                    if not eligible:
                        roots |= pid_bit

        if fa:
            for loc in fa:
                d = mem_def[loc]
                if d:
                    roots |= d
                    mem_def[loc] = 0
                vid += 1
                mem_val[loc] = -vid
                mem_slot[loc] = None
        if j == outer_end:
            for loc in state_locs:
                d = mem_def[loc]
                if d:
                    roots |= d
            for loc in rbw_outer:
                d = mem_def[loc]
                if d:
                    roots |= d

    # Mark final values of state locations + any loop-carried outer locations live
    for loc in state_locs:
        d = mem_def[loc]
        if d:
            roots |= d
    for loc in rbw_outer:
        d = mem_def[loc]
        if d:
            roots |= d

    # Backward reachability from roots via bitset propagation
    live = 0
    work = roots
    while work:
        b = work & -work
        work ^= b
        live |= b
        deps = pass_deps[b.bit_length() - 1]
        if deps:
            work |= deps & ~live

    # Build per-eligible-loop live bitmask
    masks = {}
    for j, (pid_base, t0, t1, eligible) in loop_pid_base.items():
        if not eligible:
            continue
        masks[j] = ((live >> pid_base) & ((1 << (t1 - t0)) - 1)) << t0
    return masks


def analyze_deadpass(m, cores, consts, arena, home, skip_mir=(), skip_gtile=(), tab_stream=True, dense_mids=None, dense_gather_j=(), comp=None, core_cache=None, cache_lock=None):
    """Run exact whole-pass live-tile analysis for every core in `cores`.

    Returns:
      eligible_j: sorted list of MIR indices eligible for C_TBEGM
      per_core_masks: list (len P) of dicts {j: int_bitmask}
      any_dead: bool numpy array of length len(eligible_j), True where at least one core in `cores`
                has a dead tile in [t0, t1)
      ranges: dict j -> (t0, t1)
    """
    if comp is None:
        comp = _compile_mir(m, set(skip_mir), set(skip_gtile), tab_stream)
    dense_gather_j = set(dense_gather_j)
    P = len(cores)
    gather_mids = comp["gather_mids"]
    ldr_zero_mids = comp["ldr_zero_mids"]
    used_mids = gather_mids | ldr_zero_mids
    map_counts = _build_map_tile_counts(m, cores, used_mids)
    written_all = comp["written_all"]
    ntiles = comp["ntiles"]

    # Mask of DRAM constant pages actually inspected by _analyze_core
    used_c = np.zeros(m.cpages, bool)
    for lo_c, hi_c in comp["used_const_ranges"]:
        if lo_c < m.cpages:
            used_c[max(0, lo_c):min(m.cpages, hi_c)] = True
    used_c_idx = np.flatnonzero(used_c)
    if len(used_c_idx):
        const_uni = np.full((P, m.cpages), -1, np.int64)
        const_key_arr = _uniform_pages(consts, used_c_idx)
        const_uni[:, used_c_idx] = const_key_arr
    else:
        const_uni = np.full((P, m.cpages), -1, np.int64) if m.cpages else np.zeros((P, 0), np.int64)
        const_key_arr = np.zeros((P, 0), np.int64)

    # Pre-identify read-only candidate locations actually read by _analyze_core
    read_locs = comp.get("read_locs")
    if read_locs is not None:
        ro_l1 = [i for i in range(ntiles) if i not in written_all and i in read_locs]
        ro_hm = [i for i in range(m.hpages) if (ntiles + i) not in written_all and (ntiles + i) in read_locs]
    else:
        ro_l1 = [i for i in range(ntiles) if i not in written_all]
        ro_hm = [i for i in range(m.hpages) if (ntiles + i) not in written_all]
    ro_l1_uni = _uniform_pages(arena, ro_l1) if ro_l1 else np.zeros((P, 0), np.int64)
    ro_hm_uni = _uniform_pages(home, ro_hm) if ro_hm else np.zeros((P, 0), np.int64)

    eligible_j = sorted(j for j, (_, _, el) in comp["loop_entries"].items() if el)
    ranges = {j: (comp["loop_entries"][j][0], comp["loop_entries"][j][1]) for j in eligible_j}
    full_masks = {j: sum(1 << t for t in range(ranges[j][0], ranges[j][1])) for j in eligible_j}

    # Precompute per-core minimal map-count signatures for exact core deduplication:
    # Only tiles t < max_t_mid[mid] are ever inspected.
    # For gather: 7 distinguishable states (0: empty; 1/2: zero-only partial/full;
    #   3/4: local-only partial/full; 5/6: has-halo partial/full).
    # For ldr(s_kind==0) only: 3 distinguishable states (0: empty; 1: local-only; 2: has-halo).
    max_t_mid = comp["max_t_mid"]
    mids_sorted = sorted(used_mids)
    if mids_sorted:
        sig_parts = []
        for mid in mids_sorted:
            mt = max_t_mid.get(mid, m.T)
            if mt <= 0:
                continue
            lc, hc, zc = map_counts[mid]
            lc_m, hc_m = lc[:, :mt], hc[:, :mt]
            if mid in gather_mids:
                zc_m = zc[:, :mt]
                full = ((lc_m + hc_m + zc_m) >= LANES).astype(np.uint8)
                st = np.where(
                    hc_m > 0,
                    5 + full,
                    np.where(lc_m > 0, 3 + full, np.where(zc_m > 0, 1 + full, 0)),
                ).astype(np.uint8)
            else:
                st = np.where(hc_m > 0, 2, np.where(lc_m > 0, 1, 0)).astype(np.uint8)
            sig_parts.append(st)
        map_sigs = np.concatenate(sig_parts, axis=1) if sig_parts else None
    else:
        map_sigs = None

    arena_u32 = arena.view(np.uint32)
    if core_cache is None:
        core_cache = {}
    ro_rs, ckeys = [], []
    for r in range(P):
        ro_r = {}
        au_r = ro_l1_uni[r]
        for idx_i, i in enumerate(ro_l1):
            b = int(au_r[idx_i])
            if b >= 0:
                ro_r[i] = (b, False)
            elif i < m.nsmall:
                # Non-uniform one-tile slot (scalar: lane 0 only; lanes 1..1023 may be NaN or vary)
                ro_r[i] = (int(arena_u32[r, i, 0]), True)
        if ro_hm:
            hu_r = ro_hm_uni[r]
            for idx_i, i in enumerate(ro_hm):
                b = int(hu_r[idx_i])
                if b >= 0:
                    ro_r[ntiles + i] = (b, False)
        dm_r = dense_mids[r] if dense_mids is not None else ()
        ro_rs.append(ro_r)
        ckeys.append((
            const_key_arr[r].tobytes(),
            tuple(ro_r.items()),
            map_sigs[r].tobytes() if map_sigs is not None else b"",
            frozenset(dm_r) if dm_r else None,
        ))

    # One representative core per distinct key not yet cached; cores with equal keys share a result.
    lock = cache_lock if cache_lock is not None else _NOLOCK
    with lock:
        todo = {}
        for r, ck in enumerate(ckeys):
            if ck not in core_cache and ck not in todo:
                todo[ck] = r
    if todo:
        from .. import _native
        rs = list(todo.values())
        done = _native.deadpass_analyze_cores(comp, const_uni, ro_rs, map_counts, dense_mids, dense_gather_j, rs)
        if done is None:
            job = (comp, const_uni, ro_rs, map_counts, dense_mids, dense_gather_j)
            done = _run_cores(job, rs)
        with lock:
            for ck, ms in zip(todo, done):
                core_cache.setdefault(ck, ms)

    per_core_masks = []
    any_dead = np.zeros(len(eligible_j), bool)
    for ck in ckeys:
        ms = dict(core_cache[ck])
        per_core_masks.append(ms)
        for k, j in enumerate(eligible_j):
            if ms[j] != full_masks[j]:
                any_dead[k] = True

    return eligible_j, per_core_masks, any_dead, ranges

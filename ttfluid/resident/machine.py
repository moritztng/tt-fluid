"""Lower a traced program to the device machine.

P cores; core i owns a set of cells (and the patch faces of those cells). Every vector is one 1024-lane fp32 tile per
core: lane l of a cell vector on core i is the l-th cell core i owns; lanes past the core's count are padding and
may hold anything. A scalar is a tile with the value in every lane. Three agents per core walk the same control flow:

  C  compute (the three TRISCs): fused elementwise blocks over Dest slots, reduction partials, scalar math;
  B  BRISC: halo pushes to the neighbour cores, the cross-core sum of reduction partials, outputs to the host;
  N  NCRISC: constant-map gathers (from own lanes or a halo buffer) and halo credits.

The lowered program (MIR) is a list of
    ('blk', uops, stores)       C: uops over Dest slots, then pack `stores` [(slot, reg)]
          uops: ('ld', s, reg) ('fill', s, value) ('rvf', s, reg) ('op', name, out, *ins) ('un', name, s)
                ('cpd', src, dst) ('fold', s)
    ('gather', dst, map_id, [(src, halo)])  N
    ('halo', h, x)              B pushes this core's lanes of x that other cores read into their halo slot h
    ('red', F, part)            B: F[0:P] = lane 0 of every core's `part`; F[P:] = 0 (F is a fixed zeroed tile)
    ('out', name, reg)          B (core 0)
    ('label', L) ('jump', L) ('jumpif', reg, L)       all agents
    ('sync', X, Y)              X signals, Y waits; X, Y in C B N ('C' waits on UNPACK, signals on PACK)
    ('tok',)                    C: PACK -> UNPACK order (a packed tile is read back)
Registers are IR register numbers plus temporaries; after allocation they are arena tile numbers (`phys`).
"""
import bisect
import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .analysis import PURE, live_outs, liveness
from . import krylov
from .trace import SCALAR, Space


def _multi():
    """The program carries a multi-RHS loop (--usolve / --tsolve not at default): schedule and place for its same-map
    gather runs. Otherwise the lowering is byte-identical to the one before those loops existed."""
    return (krylov.USOLVE, krylov.TSOLVE) != ("bicgstab", "bicgstab")

SCRATCH = Space("scratch", 1024)   # one-tile temporaries of a fused run

NSLOT = 4      # fp32 Dest tiles per acquire (half sync)
LANES = 1024
DBASE = 1 << 20   # phys of DRAM-homed vectors: DBASE + the slot's tile offset (Machine._place)


def bf16_rne(x):
    """fp32 -> the nearest bf16 (ties to even), as fp32; denormals flush to 0 as the unpacker does."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    w = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)
    w[np.abs(w) < np.finfo(np.float32).tiny] = 0
    return w


def bf16_bits(x):
    """bf16_rne(x) as its upper 16 bits (uint16): half the bytes, widen_bf16 gives the fp32 values back exactly."""
    from .. import _native
    res = _native.bf16_bits_finite(x)
    if res is not None:
        return res[0]
    return (bf16_rne(x).view(np.uint32) >> 16).astype(np.uint16)


def widen_bf16(h):
    return (np.asarray(h, np.uint16).astype(np.uint32) << 16).view(np.float32)


NH = 32           # halo slots per core (hcnt[NH], the sync region and the halo directory on device)
KBASE = 1 << 24   # phys of DRAM-homed fetched constants, read in place: KBASE + the constant's tile offset (coff)
BINARY = ("add", "sub", "mul", "div", "max", "min")
CMP = {"gt": "gtz", "ge": "gez", "lt": "ltz", "le": "lez", "eq": "eqz", "ne": "nez"}
UNARY = ("neg", "abs", "sqrt", "tanh", "log", "exp")


# =================================================================================================================
# partition
# =================================================================================================================
def _strips(x, n, faces=None, part=None):
    """Points into n equal strips along coordinate x (within each class of `part`, when given: every class has its own
    cuts). With faces, cells that would join strips two apart are moved one strip up until none do: a strip thinner than
    the mesh's coarsest cells (equal counts make the strip through the refinement thin) lets its two neighbours share
    faces. With `part`, a face between two classes must join the same strip, so the lower cell of such a face rises too.
    That bends each cut by one layer of cells where it meets a class boundary, so the counts stay near equal. Strips
    only rise and are bounded, so this ends."""
    strip = np.full(len(x), -1, np.int64)
    for sel in ([np.arange(len(x))] if part is None else [np.nonzero(part == k)[0] for k in range(int(part.max()) + 1)]):
        order = sel[np.argsort(x[sel], kind="stable")]
        cut = [int(round(len(sel) * k / n)) for k in range(n + 1)]
        for k in range(n):
            strip[order[cut[k]:cut[k + 1]]] = k
    if faces is not None:
        fo, fn = np.asarray(faces[0]), np.asarray(faces[1])
        while True:
            a, b = strip[fo], strip[fn]
            far = np.abs(a - b) > 1 if part is None else np.where(part[fo] == part[fn], np.abs(a - b) > 1, a != b)
            if not far.any():
                break
            strip[np.unique(np.where(a < b, fo, fn)[far])] += 1
    return strip


_RCB_POOL = None
_RCB_POOL_N = 0


def _rcb_pool(nw):
    global _RCB_POOL, _RCB_POOL_N
    nw = max(1, min(int(nw), 4))
    if nw <= 1:
        return None
    if _RCB_POOL is None or _RCB_POOL_N < nw:
        _RCB_POOL = ThreadPoolExecutor(max_workers=nw)
        _RCB_POOL_N = nw
    return _RCB_POOL


def _rcb_workers():
    try:
        return max(1, min(int(os.environ.get("OMP_NUM_THREADS", "4")), 4))
    except ValueError:
        return 4


def _left_mask_stable(cd, m):
    """Exact boolean mask of the first m indices in np.argsort(cd, kind='stable'), in O(N) via np.partition."""
    n = len(cd)
    if m <= 0:
        return np.zeros(n, bool)
    if m >= n:
        return np.ones(n, bool)
    piv = np.partition(cd, m)[m]
    lt = cd < piv
    n_lt = int(np.count_nonzero(lt))
    if n_lt < m:
        lt[np.flatnonzero(cd == piv)[:m - n_lt]] = True
    return lt


def _rcb_core(xyz, P, faces=None, pool=None):
    n_tot = len(xyz)
    parts = np.zeros(n_tot, np.int64)
    D = xyz.shape[1]
    cols = [np.ascontiguousarray(xyz[:, d]) for d in range(D)]
    idx_dt = np.int32 if n_tot < (1 << 31) else np.int64
    fo, fn = (None, None) if faces is None else (np.asarray(faces[0], idx_dt), np.asarray(faces[1], idx_dt))

    def _split_one(idx, fo, fn, k, left_buf, axis_pool):
        k1 = k // 2
        m = int(round(len(idx) * k1 / k))
        if fo is None:
            best_d, best_span = 0, -1.0
            for d in range(D):
                cd = cols[d][idx]
                sp = float(cd.max() - cd.min())
                if sp > best_span:
                    best_span, best_d = sp, d
            order = idx[np.argsort(cols[best_d][idx], kind="stable")]
            return order, m, k1, None, None, None, None
        full = len(idx) == n_tot
        if axis_pool is not None and len(idx) >= 32768 and D > 1:
            def _eval_axis(d):
                cd = cols[d] if full else cols[d][idx]
                lm = _left_mask_stable(cd, m)
                if full:
                    lb = lm
                else:
                    lb = np.zeros(n_tot, bool)
                    lb[idx[lm]] = True
                c = int(np.count_nonzero(lb[fo] != lb[fn]))
                return c, d, cd, lm, lb
            futs = [axis_pool.submit(_eval_axis, d) for d in range(D)]
            res = [f.result() for f in futs]
            best_c, best_d, best_cd, best_lm, best_lb = min(res, key=lambda x: (x[0], x[1]))
            lo_f, ln_f = best_lb[fo], best_lb[fn]
            lf = lo_f & ln_f
            rf = (~lo_f) & (~ln_f)
            f_left_ord = axis_pool.submit(lambda: (np.flatnonzero(best_lm).astype(idx_dt) if full else idx[best_lm])[np.argsort(best_cd[best_lm], kind="stable")])
            f_right_ord = axis_pool.submit(lambda: (np.flatnonzero(~best_lm).astype(idx_dt) if full else idx[~best_lm])[np.argsort(best_cd[~best_lm], kind="stable")])
            fl = axis_pool.submit(lambda: (fo[lf], fn[lf]))
            rfo, rfn = fo[rf], fn[rf]
            lfo, lfn = fl.result()
            l_ord = f_left_ord.result()
            r_ord = f_right_ord.result()
            return (l_ord, r_ord), m, k1, lfo, lfn, rfo, rfn
        best_c, best_d, best_cd, best_lm = None, -1, None, None
        for d in range(D):
            cd = cols[d] if full else cols[d][idx]
            lm = _left_mask_stable(cd, m)
            if full:
                c = int(np.count_nonzero(lm[fo] != lm[fn]))
            else:
                left_buf[idx] = lm
                c = int(np.count_nonzero(left_buf[fo] != left_buf[fn]))
            if best_c is None or c < best_c:
                best_c, best_d, best_cd, best_lm = c, d, cd, lm
        if full:
            lo_f, ln_f = best_lm[fo], best_lm[fn]
        else:
            if best_d != D - 1:
                left_buf[idx] = best_lm
            lo_f, ln_f = left_buf[fo], left_buf[fn]
        lf = lo_f & ln_f
        rf = (~lo_f) & (~ln_f)
        l_idx = np.flatnonzero(best_lm).astype(idx_dt) if full else idx[best_lm]
        r_idx = np.flatnonzero(~best_lm).astype(idx_dt) if full else idx[~best_lm]
        l_ord = l_idx[np.argsort(best_cd[best_lm], kind="stable")]
        r_ord = r_idx[np.argsort(best_cd[~best_lm], kind="stable")]
        return (l_ord, r_ord), m, k1, fo[lf], fn[lf], fo[rf], fn[rf]

    def rec_serial(idx, fo, fn, p0, k, left_buf):
        if k == 1:
            parts[idx] = p0
            return
        res_ord, m, k1, lfo, lfn, rfo, rfn = _split_one(idx, fo, fn, k, left_buf, None)
        if isinstance(res_ord, tuple):
            l_ord, r_ord = res_ord
        else:
            l_ord, r_ord = res_ord[:m], res_ord[m:]
        rec_serial(l_ord, lfo, lfn, p0, k1, left_buf)
        rec_serial(r_ord, rfo, rfn, p0 + k1, k - k1, left_buf)

    if pool is None or P < 2 or n_tot < 16384:
        rec_serial(np.arange(n_tot, dtype=idx_dt), fo, fn, 0, P, np.zeros(n_tot, bool))
        return parts

    # BFS expand top levels (up to 4 subtrees) using pool for 3-axis partition + parallel half-sorts, then run subtrees in parallel
    frontier = [(np.arange(n_tot, dtype=idx_dt), fo, fn, 0, P)]
    left_root = np.zeros(n_tot, bool)
    while len(frontier) < 4 and any(k > 1 and len(idx) >= 16384 for idx, _, _, _, k in frontier):
        nxt = []
        for idx, cfo, cfn, p0, k in frontier:
            if k == 1:
                parts[idx] = p0
                continue
            res_ord, m, k1, lfo, lfn, rfo, rfn = _split_one(idx, cfo, cfn, k, left_root, pool)
            if isinstance(res_ord, tuple):
                l_ord, r_ord = res_ord
            else:
                l_ord, r_ord = res_ord[:m], res_ord[m:]
            nxt.append((l_ord, lfo, lfn, p0, k1))
            nxt.append((r_ord, rfo, rfn, p0 + k1, k - k1))
        frontier = nxt

    def _run_sub(task):
        idx, cfo, cfn, p0, k = task
        rec_serial(idx, cfo, cfn, p0, k, np.zeros(n_tot, bool))

    if len(frontier) == 1:
        _run_sub(frontier[0])
    else:
        for f in [pool.submit(_run_sub, t) for t in frontier]:
            f.result()
    return parts


def rcb(xyz, P, chips=None, faces=None):
    """Recursive coordinate bisection of points into P parts of near-equal size. chips = K > 1: chip first, for a
    line of K chips: K equal strips along the longest axis (strip k on chip k, neighbours one hop apart, _strips), then
    bisection of each strip into its P / K cores. chips = (R, C): chip first, for an R x C mesh of chips: C strips along
    the longest axis, each cut into R along the other axis that cuts fewer faces, block (r, c) on chip r * C + c. Every
    face joins a block to itself or to the block above, below, left or right of it, so row-major placement is one
    hop. A line's interface is a whole cross-section of the mesh however many chips there are; a grid's is 1 / R of
    it, which is what lets a mesh whose cross-section overflows a gateway core run at all. faces = (owner, neighbour)
    of the internal faces: each bisection cuts along the axis that cuts the fewest faces, not the longest one. On a mesh with a thin dense layer (the
    refinement above occDrivAer's ground) the longest axis slices the layer into parts 2-3 cells thick, almost all
    halo: the worst core's halo, which sizes every core's halo buffer, drops 3.3x on the coarse occDrivAer."""
    pool = _rcb_pool(_rcb_workers())
    if chips and chips != 1:
        d = int(np.argmax(xyz.max(0) - xyz.min(0)))
        if isinstance(chips, tuple):
            (R, C), best = chips, None
            col = _strips(xyz[:, d], C, faces)
            for e in (e for e in range(xyz.shape[1]) if e != d):
                row = _strips(xyz[:, e], R, faces, col)
                ncut = len(xyz) if faces is None else int(np.sum(row[faces[0]] != row[faces[1]]))
                if best is None or ncut < best[0]:
                    best = ncut, row
            strip, chips = best[1] * C + col, R * C
        else:
            strip = _strips(xyz[:, d], chips, faces)
        parts = np.full(len(xyz), -1, np.int64)
        per = P // chips
        fo_all, fn_all = (None, None) if faces is None else (np.asarray(faces[0]), np.asarray(faces[1]))
        so_all, sn_all = (None, None) if faces is None else (strip[fo_all], strip[fn_all])
        loc_dt = np.int32 if len(xyz) < (1 << 31) else np.int64
        strip_tasks = []
        for k in range(chips):
            sel = np.flatnonzero(strip == k)
            sub = None
            if faces is not None:   # the strip's internal faces, renumbered to the strip
                inner = (so_all == k) & (sn_all == k)
                loc = np.full(len(xyz), -1, loc_dt)
                loc[sel] = np.arange(len(sel), dtype=loc_dt)
                sub = (loc[fo_all[inner]], loc[fn_all[inner]])
            strip_tasks.append((k, sel, sub))
        if pool is not None and len(strip_tasks) >= 2 and len(xyz) >= 16384:
            if len(strip_tasks) == 2 and per >= 2:
                # 2 strips on 4 threads: run each strip with its own 2-thread sub-pool so all 4 CPUs stay busy
                def _do_strip2(t):
                    k, sel, sub = t
                    with ThreadPoolExecutor(max_workers=2) as sub_pool:
                        return k, sel, _rcb_core(xyz[sel], per, faces=sub, pool=sub_pool)
                for fut in [pool.submit(_do_strip2, t) for t in strip_tasks]:
                    k, sel, res = fut.result()
                    parts[sel] = res + k * per
            else:
                def _do_strip(t):
                    k, sel, sub = t
                    return k, sel, _rcb_core(xyz[sel], per, faces=sub, pool=None)
                for fut in [pool.submit(_do_strip, t) for t in strip_tasks]:
                    k, sel, res = fut.result()
                    parts[sel] = res + k * per
        else:
            for k, sel, sub in strip_tasks:
                parts[sel] = _rcb_core(xyz[sel], per, faces=sub, pool=pool) + k * per
        return parts
    return _rcb_core(xyz, P, faces=faces, pool=pool)


def chip_split(P, chip_cores, chip_line):
    """rcb's chips argument for P cores, chip_cores a chip: chip_line True for a line of chips, (R, C) for a grid."""
    return None if not (chip_cores and chip_line) else chip_line if isinstance(chip_line, tuple) else P // chip_cores


def mesh_faces(mesh):
    """(owner, neighbour) of a mesh's internal faces, rcb's faces argument."""
    return mesh.owner[:mesh.nInternalFaces], mesh.neighbour


def _quarter(m, r, Q):
    """Position of entry m of a run of r in index order once each 4Q-long stretch is split into 4 interleaved quarters
    (4 * (j % q) + j // q, j = m - stretch start), so index neighbours sit 4 lanes apart. A permutation of the run: the
    last stretch interleaves its first 4 * (len // 4) entries and keeps the rest in place."""
    base = m - m % (4 * Q)
    q = np.minimum(4 * Q, r - base) // 4
    j = m - base
    return np.where(j < 4 * q, base + 4 * (j % np.maximum(q, 1)) + j // np.maximum(q, 1), m)


def quarter_lanes(owner, P, Q):
    """Lanes of a partition in index order, each run of 4Q lanes split into 4 interleaved quarters (lane 4 * (m % Q) + m
    // Q), so index neighbours (x +- 1 in a block-structured mesh) sit 4 lanes apart: a lane shift, not a residue entry,
    except at the 3 quarter seams per run. A core's last, shorter run uses its own quarter, so at most 3 lanes idle."""
    lane = np.zeros(len(owner), np.int64)
    for i in range(P):
        idx = np.nonzero(owner == i)[0]
        m = np.arange(len(idx))
        base = m - m % (4 * Q)
        r = np.minimum(4 * Q, len(idx) - base)
        q = -(-r // 4)
        lane[idx] = base + 4 * ((m - base) % q) + (m - base) // q
    return lane


class Layout:
    """Owner core and lane of every element of every space."""

    def __init__(self, prog, cell_owner, P, cell_lane=None, amg_vec=False, ptiles=False, follow=False):
        self.P = P
        self.owner, self.lane, self.count = {}, {}, {}
        spaces = [prog.cells] + list(prog.pspace.values())
        from .. import _native
        for sp in spaces:
            if getattr(sp, "stack", None) is not None:   # block k at lanes k w + (lane in base), sa._stack
                base, S, w = sp.stack
                idx_sp = np.arange(sp.n)
                own = self.owner[base.name][idx_sp % base.n]
                lane = (idx_sp // base.n) * w + self.lane[base.name][idx_sp % base.n]
                cnt = np.full(P, S * w, np.int64)
            elif sp is prog.cells and cell_lane is not None:
                own = cell_owner
                lane = np.asarray(cell_lane, np.int64)
                cnt = _native.layout_cell_cnt(own, lane, P)
                if cnt is None:
                    cnt = np.array([lane[own == i].max(initial=-1) + 1 for i in range(P)])
            else:
                own = cell_owner if sp is prog.cells else cell_owner[sp.cells]
                cl_sp = (self.lane[prog.cells.name][sp.cells]
                         if (follow and sp.cells is not None) else None)
                sc = getattr(sp, "slot_counts", None) if (follow and sp.cells is not None) else None
                nat = _native.layout_space_lanes(own, P, cl_sp, sc)
                if nat is not None:
                    lane, cnt = nat
                else:
                    cnt = np.bincount(own, minlength=P).astype(np.int64)
                    lane = np.zeros(sp.n, np.int64)
                    if follow and sp.cells is not None:
                        keys = (np.arange(sp.n), cl_sp)
                        order = np.lexsort(keys + (own,) if sc is None else keys + (-np.asarray(sc, np.int64), own))
                    else:
                        order = np.argsort(own, kind="stable")
                    lane[order] = np.arange(sp.n) - (np.cumsum(cnt) - cnt)[own[order]]
            self.owner[sp.name], self.lane[sp.name], self.count[sp.name] = own, lane, cnt
        # vector spaces: the cells, and any patch space with more than a tile's elements on one core (motorBike's
        # surface); each takes T tiles per core, T from the widest
        # amg_vec: every multigrid space is a vector register too (one tile or more), so --l1 can home it in DRAM
        self.wide = {sp.name for sp in spaces if sp is prog.cells or self.count[sp.name].max() > LANES
                     or (amg_vec and sp.name.startswith("amg"))}
        self.T = -(-max(int(self.count[n].max()) for n in self.wide) // LANES)
        # multigrid spaces (amg<l>, amg<l>f) take their own tile count, and with ptiles the wide patch spaces too (a
        # body surface is a few tiles a core, not the cells' T); otherwise the widest one's, so a program lowers as before
        ownt = lambda n: n.startswith("amg") or (ptiles and n != prog.cells.name)
        self.Ts = {n: max(1, -(-int(self.count[n].max()) // LANES)) if ownt(n) else self.T for n in self.wide}

    def scatter(self, space, values, T=1):
        """Global vector -> (P, T * LANES): T tiles per core."""
        out = np.zeros((self.P, T * LANES), values.dtype)
        ln = self.lane[space.name]
        if ln.size and ln.max() >= T * LANES:      # a --sliced register: its first T tiles only
            k = ln < T * LANES
            out[self.owner[space.name][k], ln[k]] = values[k]
            return out
        out[self.owner[space.name], ln] = values
        return out

    def collect(self, space, tiles):
        return tiles[self.owner[space.name], self.lane[space.name]]


# =================================================================================================================
# IR clean-up: constant folding, dead code, copy coalescing
# =================================================================================================================
def _ews_reads(run):
    return {a for x in run for a in (x[3:] if x[0] == "ew" else x[2:3])}


def _uses_defs(ins):
    op = ins[0]
    if op == "ew":
        return list(ins[3:]), [ins[1]]
    if op == "gather":
        return [s for s, _, _ in ins[2]], [ins[1]]
    if op == "reduce":
        return [ins[3]], [ins[1]]
    if op in ("copy", "bsum"):
        return [ins[2]], [ins[1]]
    if op in ("const", "state", "imm"):
        return [], [ins[1]]
    if op == "jumpif":
        return [ins[1]], []
    if op == "out":
        return [ins[2]], []
    if op == "keep":
        return list(ins[1]), []
    return [], []


EWF = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "max": np.maximum,
       "min": np.minimum, "pow": np.power, "neg": np.negative, "abs": np.abs, "sqrt": np.sqrt, "tanh": np.tanh,
       "log": np.log, "exp": np.exp, "gt": np.greater, "ge": np.greater_equal, "lt": np.less,
       "le": np.less_equal, "eq": np.equal, "ne": np.not_equal, "where": lambda c, a, b: np.where(c != 0, a, b)}


def fold_constants(code, space, dtype):
    """Constant folding + algebraic zero/identity simplification + optimistic zero-state propagation.
    Eliminates dead empty-dimension arithmetic/gathers (e.g. U[:, ~solutionD], zero Sf/dCC/dlim components)
    and uniform-mask selects (where(1, a, b) -> a) before CSE/lowering."""
    F = np.dtype(dtype).type
    defs = Counter(d for ins in code for d in _uses_defs(ins)[1])
    base_imm = {ins[1]: F(ins[2]) for ins in code if ins[0] == "imm" and defs[ins[1]] == 1}
    base_zconst = {ins[1] for ins in code if ins[0] == "const" and defs[ins[1]] == 1 and not np.any(ins[2])}

    # Optimistic fixed-point proof of identically-zero state registers:
    # A state register initialized to all 0.0 whose only subsequent definitions are copies from
    # provably-zero values remains 0.0 at every program point on every iteration (by induction).
    state_writes = {}
    cand = set()
    for ins in code:
        if ins[0] == "state" and not np.any(ins[2]):
            cand.add(ins[1])
            state_writes[ins[1]] = []
    for ins in code:
        if ins[0] == "state":
            continue
        for d in _uses_defs(ins)[1]:
            if d in cand:
                if ins[0] == "copy":
                    state_writes[d].append(ins[2])
                else:
                    cand.discard(d)

    def _analyze(zero_states):
        imm = dict(base_imm)
        for r in base_zconst:
            imm[r] = F(0.0)
        for r in zero_states:
            imm[r] = F(0.0)
        alias = {}

        def R(r):
            while r in alias:
                r = alias[r]
            return r

        for ins in code:
            op = ins[0]
            if op == "ew" and defs[ins[1]] == 1:
                r, fn = ins[1], ins[2]
                args = [R(a) for a in ins[3:]]
                if all(a in imm for a in args):
                    with np.errstate(all="ignore"):
                        imm[r] = F(EWF[fn](*[imm[a] for a in args]))
                elif fn == "mul":
                    a, b = args
                    if (a in imm and imm[a] == 0.0) or (b in imm and imm[b] == 0.0):
                        imm[r] = F(0.0)
                    elif a in imm and imm[a] == 1.0 and defs[b] == 1 and space[b] is space[r]:
                        alias[r] = b
                    elif b in imm and imm[b] == 1.0 and defs[a] == 1 and space[a] is space[r]:
                        alias[r] = a
                elif fn == "add":
                    a, b = args
                    if a in imm and imm[a] == 0.0 and defs[b] == 1 and space[b] is space[r]:
                        alias[r] = b
                    elif b in imm and imm[b] == 0.0 and defs[a] == 1 and space[a] is space[r]:
                        alias[r] = a
                elif fn == "sub":
                    a, b = args
                    if b in imm and imm[b] == 0.0 and defs[a] == 1 and space[a] is space[r]:
                        alias[r] = a
                    # Do NOT fold sub(a, a) -> 0.0: program.py uses (v - v) != 0.0 as the
                    # IEEE-754 non-finite (Inf/NaN) divergence exit guard.
                elif fn == "div":
                    a, b = args
                    if a in imm and imm[a] == 0.0:
                        imm[r] = F(0.0)
                    elif b in imm and imm[b] == 1.0 and defs[a] == 1 and space[a] is space[r]:
                        alias[r] = a
                elif fn == "where":
                    c, a, b = args
                    if c in imm:
                        src = a if imm[c] != 0.0 else b
                        if src in imm:
                            imm[r] = imm[src]
                        elif defs[src] == 1 and space[src] is space[r]:
                            alias[r] = src
                    elif a == b:
                        if a in imm:
                            imm[r] = imm[a]
                        elif defs[a] == 1 and space[a] is space[r]:
                            alias[r] = a
                elif fn in ("max", "min") and args[0] == args[1]:
                    a = args[0]
                    if a in imm:
                        imm[r] = imm[a]
                    elif defs[a] == 1 and space[a] is space[r]:
                        alias[r] = a
            elif op == "gather" and defs[ins[1]] == 1:
                if all(R(s) in imm and imm[R(s)] == 0.0 for s, _, _ in ins[2]):
                    imm[ins[1]] = F(0.0)
            elif op == "bsum" and defs[ins[1]] == 1:
                a = R(ins[2])
                if a in imm and imm[a] == 0.0:
                    imm[ins[1]] = F(0.0)
            elif op == "reduce" and defs[ins[1]] == 1:
                a = R(ins[3])
                if a in imm:
                    v = imm[a]
                    imm[ins[1]] = F(v * space[ins[3]].n) if ins[2] == "sum" else v
        return imm, alias

    while True:
        imm, alias = _analyze(cand)
        def R(r):
            while r in alias:
                r = alias[r]
            return r
        bad = {r for r in cand if any(not (R(s) in imm and imm[R(s)] == 0.0) for s in state_writes[r])}
        if not bad:
            break
        cand -= bad

    # Ensure a dedicated imm(0.0) register exists if we substitute zero_states or zero_consts.
    z0 = next((r for r, v in base_imm.items() if v == 0.0), None)
    need_z0 = bool(cand or base_zconst)
    out = []
    if need_z0 and z0 is None:
        z0 = len(space)
        space.append(SCALAR)
        out.append(("imm", z0, 0.0))

    def rn(r):
        r = R(r)
        if r in cand:
            return z0
        return r

    # Any register read as a non-zero gather source must stay in its non-SCALAR space (gather cannot read SCALAR).
    gather_keep = set()
    for ins in code:
        if ins[0] == "gather" and ins[1] not in imm:
            for s, _, _ in ins[2]:
                rs = R(s)
                if not (rs in imm and imm[rs] == 0.0):
                    gather_keep.add(rs)
                    gather_keep.add(s)

    # Registers that become true immediates (not state regs or non-zero gather sources).
    folded_imm = {r: v for r, v in imm.items() if r not in cand and r not in base_imm and r not in gather_keep}
    for r in folded_imm:
        space[r] = SCALAR

    for ins in code:
        op = ins[0]
        if op == "state":
            out.append(ins)
        elif op == "const":
            if ins[1] in folded_imm:
                out.append(("imm", ins[1], 0.0))
            else:
                out.append(ins)
        elif op == "imm":
            out.append(ins)
        elif op == "ew":
            r = ins[1]
            if r in alias:
                continue
            if r in folded_imm:
                out.append(("imm", r, float(folded_imm[r])))
            else:
                out.append(("ew", r, ins[2]) + tuple(rn(a) for a in ins[3:]))
        elif op == "gather":
            r = ins[1]
            if r in folded_imm:
                out.append(("imm", r, 0.0))
            else:
                # Never leave a SCALAR imm(0.0) inside a partially-zero gather; drop zero parts if disjoint from earlier parts.
                parts = []
                covered = None
                for s, dst, pos in ins[2]:
                    rs = R(s)
                    if rs in imm and imm[rs] == 0.0:
                        if not parts:
                            continue   # leading zero part is a no-op (gather zero-inits unwritten lanes)
                        if covered is None:
                            covered = np.zeros(space[r].n, bool)
                            for _, pd, _ in parts:
                                covered[pd] = True
                        if not covered[dst].any():
                            continue
                        # Overwrites an earlier non-zero lane with 0.0: keep original non-SCALAR source if available
                        assert space[s] is not SCALAR, (ins, s)
                        parts.append((s, dst, pos))
                        covered[dst] = True
                    else:
                        assert space[rs] is not SCALAR, (ins, rs)
                        parts.append((rs, dst, pos))
                        if covered is not None:
                            covered[dst] = True
                if not parts:
                    space[r] = SCALAR
                    out.append(("imm", r, 0.0))
                else:
                    out.append(("gather", r, parts))
        elif op == "bsum":
            r = ins[1]
            if r in folded_imm:
                out.append(("imm", r, 0.0))
            else:
                out.append(("bsum", r, rn(ins[2])))
        elif op == "reduce":
            r = ins[1]
            if r in folded_imm:
                out.append(("imm", r, float(folded_imm[r])))
            else:
                out.append(("reduce", r, ins[2], rn(ins[3])))
        elif op == "copy":
            # Only drop zero-state copies for cell-space vectors; keeping one-tile patch copies preserves their
            # post-multigrid kill point so they do not stay live across the multigrid setup (+4 KB L1/reg).
            if ins[1] in cand and space[ins[1]] is not SCALAR and not space[ins[1]].name.startswith("patch:"):
                continue
            out.append(("copy", ins[1], rn(ins[2])))
        elif op == "jumpif":
            out.append(("jumpif", rn(ins[1]), ins[2]))
        elif op == "out":
            out.append(("out", ins[1], rn(ins[2])))
        elif op == "keep":
            out.append(("keep", sorted({r if r in cand else rn(r) for r in ins[1]})))
        else:
            out.append(ins)
    return out


def _aid(a):
    """An index array's identity by its memory (base pointer, shape, strides, dtype): the trace's index arrays are
    constant views, so equal identity is equal content; equal content elsewhere is only a missed match."""
    a = np.asarray(a)
    return (a.__array_interface__["data"][0], a.shape, a.strides, a.dtype.str)


def _acid(a):
    """An index array's identity by its content (dtype, shape, digest of the bytes): --cse 2. The tracer builds equal
    index arrays again per caller (interp and grad of one field from two schemes), and by memory identity those
    gathers never match, so everything computed from them is computed and gathered once per caller."""
    from .. import _native
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, _native.hash128(a))


def _cfg_dom(code):
    """Basic blocks, reachable set, dominator-tree children, and per-block kill sets.
    kill_at[b]: registers defined on any path from the end of idom[b] to the start of b without revisiting idom[b]."""
    targets = {ins[-1] for ins in code if ins[0] in ("jump", "jumpif")}
    blocks, cur = [], []
    for ins in code:
        if ins[0] == "label" and ins[1] in targets and cur:
            blocks.append(cur)
            cur = []
        cur.append(ins)
        if ins[0] in ("jump", "jumpif"):
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    nb = len(blocks)
    lbl_blk = {ins[1]: b for b, blk in enumerate(blocks) for ins in blk if ins[0] == "label"}
    succ = [[] for _ in range(nb)]
    pred = [[] for _ in range(nb)]
    for b, blk in enumerate(blocks):
        last = blk[-1]
        if last[0] == "jump":
            ss = [lbl_blk[last[1]]]
        elif last[0] == "jumpif":
            ss = ([b + 1] if b + 1 < nb else []) + [lbl_blk[last[2]]]
        else:
            ss = [b + 1] if b + 1 < nb else []
        for s in dict.fromkeys(ss):
            succ[b].append(s)
            pred[s].append(b)
    reach, stk = set(), [0] if nb else []
    while stk:
        b = stk.pop()
        if b not in reach:
            reach.add(b)
            stk.extend(succ[b])
    dom = {0: {0}} if nb else {}
    for b in reach:
        if b != 0:
            dom[b] = set(reach)
    changed = True
    while changed:
        changed = False
        for b in sorted(reach):
            if b == 0:
                continue
            ps = [p for p in pred[b] if p in reach]
            nd = {b} | (set.intersection(*(dom[p] for p in ps)) if ps else set())
            if nd != dom[b]:
                dom[b] = nd
                changed = True
    children = defaultdict(list)
    idom = {}
    for b in sorted(reach):
        if b == 0:
            continue
        need = len(dom[b]) - 1
        p = next(d for d in dom[b] if d != b and len(dom[d]) == need)
        idom[b] = p
        children[p].append(b)
    b_defs = [{d for ins in blk for d in _uses_defs(ins)[1]} for blk in blocks]
    kill_at = {0: set()}
    for b in reach:
        if b == 0:
            continue
        p = idom[b]
        seen = set()
        q = [x for x in pred[b] if x in reach and x != p]
        while q:
            u = q.pop()
            if u in seen or u == p:
                continue
            seen.add(u)
            for x in pred[u]:
                if x in reach and x != p and x not in seen:
                    q.append(x)
        k = set()
        for u in seen:
            k |= b_defs[u]
        kill_at[b] = k
    return blocks, reach, children, kill_at


def cse(code, content=False, cfg=False):
    """Value numbering: an ew / gather / bsum / reduce that repeats an earlier one (same op on the same registers) is
    dropped and its uses read the earlier result. Same operations on the same values, so bit-exact; what goes is the
    trace's recomputation (grad U built three times in the momentum phase, interp of one field per caller, ...).
    Only single-definition registers take part as results. A copy into a register forgets every entry that reads it;
    with cfg=False a jump target forgets everything, with cfg=True (--cse 3) dominator-tree value numbering forgets
    only entries whose result or operands are written on a path from idom(b) to b (keeping p, k, U[1..2], grad(p),
    grad(k) live across Krylov solves that do not touch them)."""
    if content:   # equal index arrays match whatever object holds them (--cse 2+), memoised by view identity
        _cmemo = {}
        def aid(a):
            if isinstance(a, np.ndarray):
                k = _aid(a)
                v = _cmemo.get(k)
                if v is None:
                    v = _acid(a)
                    _cmemo[k] = v
                return v
            return _acid(a)
    else:
        aid = _aid
    defs = Counter(d for ins in code for d in _uses_defs(ins)[1])
    if not cfg:
        targets = {ins[-1] for ins in code if ins[0] in ("jump", "jumpif")}
        memo, readers, ren, out = {}, defaultdict(list), {}, []
        rn = lambda r: ren.get(r, r)
        for ins in code:
            op = ins[0]
            if op == "label" and ins[1] in targets:
                memo.clear()
                readers.clear()
            if op == "ew":
                ins = ins[:3] + tuple(rn(a) for a in ins[3:])
                args = ins[3:]
                key = ("ew", ins[2]) + (tuple(sorted(args)) if ins[2] in ("add", "mul") else args)
            elif op == "gather":
                ins = ("gather", ins[1], [(rn(s), c, p) for s, c, p in ins[2]])
                args = tuple(s for s, _, _ in ins[2])
                key = ("gather",) + tuple((s, aid(c), aid(p)) for s, c, p in ins[2])
            elif op == "bsum":
                ins, args = ("bsum", ins[1], rn(ins[2])), (rn(ins[2]),)
                key = ("bsum",) + args
            elif op == "reduce":
                ins, args = ("reduce", ins[1], ins[2], rn(ins[3])), (rn(ins[3]),)
                key = ("reduce", ins[2]) + args
            else:
                if op == "copy":
                    ins = ("copy", ins[1], rn(ins[2]))
                    for k in readers.pop(ins[1], ()):
                        memo.pop(k, None)
                    for k in [k for k, v in memo.items() if v == ins[1]]:
                        del memo[k]
                elif op == "jumpif":
                    ins = ("jumpif", rn(ins[1]), ins[2])
                elif op == "out":
                    ins = ("out", ins[1], rn(ins[2]))
                elif op == "keep":
                    ins = ("keep", sorted({rn(r) for r in ins[1]}))
                out.append(ins)
                continue
            r = ins[1]
            if defs[r] == 1 and key in memo:
                ren[r] = memo[key]
                continue
            if defs[r] == 1:
                memo[key] = r
                for a in set(args):
                    if defs[a] > 1:
                        readers[a].append(key)
            out.append(ins)
        return out, ren

    blocks, reach, children, kill_at = _cfg_dom(code)
    out_blocks = [list(blk) for blk in blocks]
    all_ren = {}

    def walk(b, memo, vkey, readers, ren):
        rn = lambda r: ren.get(r, r)

        def kill(reg):
            k0 = vkey.pop(reg, None)
            if k0 is not None:
                memo.pop(k0, None)
            for k in readers.pop(reg, ()):
                v = memo.pop(k, None)
                if v is not None:
                    vkey.pop(v, None)

        for d in kill_at[b]:
            kill(d)
        bout = []
        for ins in blocks[b]:
            op = ins[0]
            if op == "ew":
                ins = ins[:3] + tuple(rn(a) for a in ins[3:])
                args = ins[3:]
                key = ("ew", ins[2]) + (tuple(sorted(args)) if ins[2] in ("add", "mul") else args)
            elif op == "gather":
                ins = ("gather", ins[1], [(rn(s), c, p) for s, c, p in ins[2]])
                args = tuple(s for s, _, _ in ins[2])
                key = ("gather",) + tuple((s, aid(c), aid(p)) for s, c, p in ins[2])
            elif op == "bsum":
                ins, args = ("bsum", ins[1], rn(ins[2])), (rn(ins[2]),)
                key = ("bsum",) + args
            elif op == "reduce":
                ins, args = ("reduce", ins[1], ins[2], rn(ins[3])), (rn(ins[3]),)
                key = ("reduce", ins[2]) + args
            else:
                if op == "copy":
                    ins = ("copy", ins[1], rn(ins[2]))
                    kill(ins[1])
                elif op == "jumpif":
                    ins = ("jumpif", rn(ins[1]), ins[2])
                elif op == "out":
                    ins = ("out", ins[1], rn(ins[2]))
                elif op == "keep":
                    ins = ("keep", sorted({rn(r) for r in ins[1]}))
                bout.append(ins)
                continue
            r = ins[1]
            if defs[r] == 1 and key in memo:
                ren[r] = all_ren[r] = memo[key]
                continue
            if defs[r] == 1:
                memo[key] = r
                vkey[r] = key
                for a in set(args):
                    readers.setdefault(a, []).append(key)
            else:
                kill(r)
            bout.append(ins)
        out_blocks[b] = bout
        ch = children[b]
        nch = len(ch)
        for ci, c in enumerate(ch):
            if ci + 1 < nch:
                walk(c, dict(memo), dict(vkey), {a: list(ks) for a, ks in readers.items()}, dict(ren))
            else:
                walk(c, memo, vkey, readers, ren)

    if blocks:
        walk(0, {}, {}, {}, {})
    return [ins for blk in out_blocks for ins in blk], all_ren


def pull_gather(code, space, max_ops=16):
    """Pull a full-coverage cell gather through a pure elementwise DAG when every leaf is either a scalar immediate or
    already gathered through the exact same (dst, pos) map in dominating scope: gather(f(a, b)) -> f(gather(a), gather(b)).
    Bit-exact (every lane i runs the same fp32 operations in the same order on the same neighbour values); drops all 9
    gathers and 9 halos of the momentum stress tensor T = nuEff * dev2(T(grad U)) since nuEff and grad U are already
    gathered through cnbr."""
    defs = Counter(d for ins in code for d in _uses_defs(ins)[1])
    imms = {ins[1] for ins in code if ins[0] == "imm"}
    blocks, reach, children, kill_at = _cfg_dom(code)
    out_blocks = [list(blk) for blk in blocks]
    full_cache = {}
    mid_cache = {}
    arange_cache = {}

    def is_full_arange(dst, n):
        k = (id(dst), n)
        v = full_cache.get(k)
        if v is None:
            a = np.asarray(dst)
            if a.ndim == 1 and a.size == n and (n == 0 or (a[0] == 0 and a[-1] == n - 1)):
                ar = arange_cache.get(n)
                if ar is None:
                    ar = np.arange(n, dtype=a.dtype)
                    arange_cache[n] = ar
                v = bool(np.array_equal(a, ar))
            else:
                v = False
            full_cache[k] = v
        return v

    ac_memo = {}

    def acid(a):
        if isinstance(a, np.ndarray):
            k = _aid(a)
            v = ac_memo.get(k)
            if v is None:
                v = _acid(a)
                ac_memo[k] = v
            return v
        return _acid(a)

    def mid_of(dst, pos):
        k = (id(dst), id(pos))
        v = mid_cache.get(k)
        if v is None:
            v = (acid(dst), acid(pos))
            mid_cache[k] = v
        return v

    npull = [0]

    def walk(b, g_in, g_dep_in, ew_in, ew_dep_in):
        g_avail = dict(g_in)                                    # (mid_key, src) -> gathered reg
        g_dep = {r: list(ks) for r, ks in g_dep_in.items()}     # reg -> list of (mid_key, src) keys depending on reg
        ew_def = dict(ew_in)                                    # reg -> ("ew", reg, op, *args) still valid
        ew_dep = {r: list(ds) for r, ds in ew_dep_in.items()}   # reg -> list of ew_def regs reading reg

        def kill(reg):
            for k in g_dep.pop(reg, ()):
                g_avail.pop(k, None)
            if reg in ew_def:
                del ew_def[reg]
            for d in ew_dep.pop(reg, ()):
                ew_def.pop(d, None)

        for d in kill_at[b]:
            kill(d)
        bout = []
        for ins in blocks[b]:
            op = ins[0]
            if op == "ew":
                r = ins[1]
                if defs[r] == 1 and space[r].name == "cells" and all(space[a].name in ("cells", "scalar") for a in ins[3:]):
                    ew_def[r] = ins
                    for a in set(ins[3:]):
                        if a not in imms:
                            ew_dep.setdefault(a, []).append(r)
                else:
                    kill(r)
                bout.append(ins)
            elif op == "gather":
                r, parts = ins[1], ins[2]
                if defs[r] != 1:
                    kill(r)
                    bout.append(ins)
                    continue
                if len(parts) == 1:
                    s, dst, pos = parts[0]
                    if space[s].name == "cells" and space[r] is space[s] and is_full_arange(dst, space[r].n):
                        mk = mid_of(dst, pos)
                        if (mk, s) not in g_avail and s in ew_def:
                            plan, mapped, failed = [], {}, set()

                            def can_pull(x):
                                if x in mapped:
                                    return True
                                if x in failed:
                                    return False
                                if x in imms:
                                    mapped[x] = x
                                    return True
                                if (mk, x) in g_avail:
                                    mapped[x] = g_avail[(mk, x)]
                                    return True
                                dins = ew_def.get(x)
                                if dins is None or space[x] is not space[s] or len(plan) >= max_ops:
                                    failed.add(x)
                                    return False
                                for a in dins[3:]:
                                    if not can_pull(a):
                                        failed.add(x)
                                        return False
                                if len(plan) >= max_ops:
                                    failed.add(x)
                                    return False
                                plan.append(dins)
                                mapped[x] = None
                                return True

                            if can_pull(s):
                                for idx_p, dins in enumerate(plan):
                                    orig = dins[1]
                                    out_r = r if idx_p == len(plan) - 1 else len(space)
                                    if out_r == len(space):
                                        space.append(space[r])
                                    mapped[orig] = out_r
                                    new_args = tuple(mapped[a] for a in dins[3:])
                                    bout.append(("ew", out_r, dins[2]) + new_args)
                                    # cache pulled subexpressions so sibling components (e.g. 9 entries of T) share them
                                    g_avail[(mk, orig)] = out_r
                                    g_dep.setdefault(orig, []).append((mk, orig))
                                    g_dep.setdefault(out_r, []).append((mk, orig))
                                npull[0] += 1
                                continue
                        g_avail[(mk, s)] = r
                        g_dep.setdefault(s, []).append((mk, s))
                        g_dep.setdefault(r, []).append((mk, s))
                bout.append(ins)
            else:
                for d in _uses_defs(ins)[1]:
                    kill(d)
                bout.append(ins)
        out_blocks[b] = bout
        for c in children[b]:
            walk(c, g_avail, g_dep, ew_def, ew_dep)

    if blocks:
        walk(0, {}, {}, {}, {})
    return [ins for blk in out_blocks for ins in blk], npull[0]


_PURE_SET = frozenset(PURE)


def _ir_live_outs_bits(code, strong=False):
    """Integer-bitmask equivalent of analysis.live_outs(code, strong=strong).
    Returns (reg_list, reg_id, ud, live_out_bits_in_reverse_order_generator_or_list)
    Specifically returns (reg_list, reg_id, ud, lout) where lout[i] is the live-out bitmask after code[i]."""
    n = len(code)
    labels = {ins[1]: i for i, ins in enumerate(code) if ins[0] == "label"}
    succ = [None] * n
    for i, ins in enumerate(code):
        op = ins[0]
        if op == "jump":
            succ[i] = (labels[ins[1]],)
        elif op == "jumpif":
            succ[i] = (i + 1, labels[ins[2]]) if i + 1 < n else (labels[ins[2]],)
        else:
            succ[i] = (i + 1,) if i + 1 < n else ()
    pure_set = _PURE_SET
    pure = [ins[0] in pure_set for ins in code] if strong else None
    ud = [_uses_defs(ins) for ins in code]
    reg_id = {}
    reg_bit = {}
    reg_list = []
    um = [0] * n
    dm = [0] * n
    d0_bit = [0] * n
    get_bit = reg_bit.get
    for i, (u, d) in enumerate(ud):
        mu = 0
        for r in u:
            rb = get_bit(r)
            if rb is None:
                ri = len(reg_list)
                rb = 1 << ri
                reg_id[r] = ri
                reg_bit[r] = rb
                reg_list.append(r)
            mu |= rb
        md = 0
        for r in d:
            rb = get_bit(r)
            if rb is None:
                ri = len(reg_list)
                rb = 1 << ri
                reg_id[r] = ri
                reg_bit[r] = rb
                reg_list.append(r)
            md |= rb
        um[i] = mu
        dm[i] = md
        if d:
            d0_bit[i] = reg_bit[d[0]]
    tin = {s: 0 for i, ss in enumerate(succ) for s in ss if s != i + 1}
    if not strong and n:
        # Block-level fixed point: collapse straight-line runs into (use, def) summaries
        starts = sorted({0} | set(tin.keys()) | {i + 1 for i, ins in enumerate(code) if ins[0] in ("jump", "jumpif") and i + 1 < n})
        nb = len(starts)
        b_idx = {s: b for b, s in enumerate(starts)}
        b_end = [starts[b + 1] if b + 1 < nb else n for b in range(nb)]
        b_use = [0] * nb
        b_def = [0] * nb
        b_succ = [None] * nb
        for b in range(nb):
            lo, hi = starts[b], b_end[b]
            bu = 0
            bd = 0
            for i in range(lo, hi):
                bu |= um[i] & ~bd
                bd |= dm[i]
            b_use[b] = bu
            b_def[b] = bd
            b_succ[b] = tuple(b_idx[s] for s in succ[hi - 1])
        b_in = [0] * nb
        while True:
            changed = False
            for b in range(nb - 1, -1, -1):
                out = 0
                for sb in b_succ[b]:
                    out |= b_in[sb]
                inn = (out & ~b_def[b]) | b_use[b]
                if inn != b_in[b]:
                    b_in[b] = inn
                    changed = True
            if not changed:
                break
        for s in tin:
            tin[s] = b_in[b_idx[s]]
    elif n:
        while True:
            changed = False
            nxt = 0
            for i in range(n - 1, -1, -1):
                sc = succ[i]
                if len(sc) == 1:
                    s0 = sc[0]
                    out = nxt if s0 == i + 1 else tin[s0]
                elif not sc:
                    out = 0
                else:
                    out = (nxt if sc[0] == i + 1 else tin[sc[0]]) | (nxt if sc[1] == i + 1 else tin[sc[1]])
                inn = out if (pure[i] and not (out & d0_bit[i])) else ((out & ~dm[i]) | um[i])
                if i in tin and inn != tin[i]:
                    tin[i] = inn
                    changed = True
                nxt = inn
            if not changed:
                break
    lout = [0] * n
    nxt = 0
    if strong:
        for i in range(n - 1, -1, -1):
            sc = succ[i]
            if len(sc) == 1:
                s0 = sc[0]
                out = nxt if s0 == i + 1 else tin[s0]
            elif not sc:
                out = 0
            else:
                out = (nxt if sc[0] == i + 1 else tin[sc[0]]) | (nxt if sc[1] == i + 1 else tin[sc[1]])
            lout[i] = out
            nxt = out if (pure[i] and not (out & d0_bit[i])) else ((out & ~dm[i]) | um[i])
    else:
        for i in range(n - 1, -1, -1):
            sc = succ[i]
            if len(sc) == 1:
                s0 = sc[0]
                out = nxt if s0 == i + 1 else tin[s0]
            elif not sc:
                out = 0
            else:
                out = (nxt if sc[0] == i + 1 else tin[sc[0]]) | (nxt if sc[1] == i + 1 else tin[sc[1]])
            lout[i] = out
            nxt = (out & ~dm[i]) | um[i]
    return reg_list, reg_id, ud, lout


class _BitMaskSet:
    __slots__ = ("mask", "reg_id", "extra")

    def __init__(self, mask, reg_id, extra=()):
        self.mask = mask
        self.reg_id = reg_id
        self.extra = extra

    def __contains__(self, r):
        if r in self.extra:
            return True
        ri = self.reg_id.get(r)
        return ri is not None and bool(self.mask & (1 << ri))


def _ir_liveness(code, strong=False, at=None, only=None):
    """Drop-in fast replacement for analysis.liveness using integer bitmasks."""
    reg_list, reg_id, _, lout = _ir_live_outs_bits(code, strong=strong)
    live_out = [None] * len(code)
    indices = range(len(code)) if at is None else at
    if only is not None:
        omask = 0
        for r in only:
            ri = reg_id.get(r)
            if ri is not None:
                omask |= 1 << ri
    else:
        omask = -1
    for i in indices:
        m = lout[i] & omask
        s = set()
        while m:
            lsb = m & -m
            s.add(reg_list[lsb.bit_length() - 1])
            m ^= lsb
        live_out[i] = s
    return live_out


def dce(code):
    _, reg_id, _, lout = _ir_live_outs_bits(code, strong=True)
    pure_set = set(PURE)
    return [ins for i, ins in enumerate(code) if ins[0] not in pure_set or (lout[i] & (1 << reg_id[ins[1]]))]


def coalesce(code, space):
    """Merge the two sides of every copy whose live ranges do not overlap; drop the copies that become self-copies.
    Immediates are never merged (they have no tile); two preloaded registers (const/state) are never merged."""
    pre = {ins[1] for ins in code if ins[0] in ("const", "state")}
    imm = {ins[1] for ins in code if ins[0] == "imm"}
    # interference among copy operands only: every query and every merge is between two of them
    cop = {r for ins in code if ins[0] == "copy" for r in ins[1:]}
    adj = defaultdict(set)
    if cop:
        reg_list, reg_id, ud, lout = _ir_live_outs_bits(code, strong=False)
        cop_mask = 0
        for r in cop:
            ri = reg_id.get(r)
            if ri is not None:
                cop_mask |= 1 << ri
        for i, ins in enumerate(code):
            _, d = ud[i]
            if not d:
                continue
            lo_m = lout[i] & cop_mask
            if not lo_m:
                continue
            is_copy = ins[0] == "copy"
            src_bit = (1 << reg_id[ins[2]]) if (is_copy and ins[2] in reg_id) else 0
            for x in d:
                if x not in cop:
                    continue
                m = lo_m & ~(1 << reg_id[x])
                if is_copy:
                    m &= ~src_bit
                ax = adj[x]
                while m:
                    lsb = m & -m
                    y = reg_list[lsb.bit_length() - 1]
                    ax.add(y)
                    adj[y].add(x)
                    m ^= lsb
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    members = defaultdict(lambda: None)
    for ins in code:
        if ins[0] != "copy":
            continue
        a, b = find(ins[1]), find(ins[2])
        if a == b or a in imm or b in imm or (a in pre and b in pre) or space[a] is not space[b]:
            continue
        if b in adj[a]:
            continue
        if b in pre:          # keep the preloaded register as the representative
            a, b = b, a
        parent[b] = a
        for y in adj.pop(b, ()):
            adj[y].discard(b)
            if y != a:
                adj[y].add(a)
                adj[a].add(y)
    ren = lambda r: find(r)

    def rn(ins):
        op = ins[0]
        if op == "ew":
            return ("ew", ren(ins[1]), ins[2]) + tuple(ren(a) for a in ins[3:])
        if op == "gather":
            return ("gather", ren(ins[1]), [(ren(s), d, p) for s, d, p in ins[2]])
        if op == "reduce":
            return ("reduce", ren(ins[1]), ins[2], ren(ins[3]))
        if op in ("copy", "bsum"):
            return (op, ren(ins[1]), ren(ins[2]))
        if op == "jumpif":
            return ("jumpif", ren(ins[1]), ins[2])
        if op == "out":
            return ("out", ins[1], ren(ins[2]))
        if op in ("const", "state"):
            return (op, ren(ins[1]), ins[2])
        if op == "keep":
            return ("keep", sorted({ren(r) for r in ins[1]}))
        return ins
    out = [rn(ins) for ins in code]
    out = [ins for ins in out if not (ins[0] == "copy" and ins[1] == ins[2])]
    return out, ren


# =================================================================================================================
# gather maps and the halo plan
# =================================================================================================================
HRUN = 8   # hrun: shortest halo run moved by one NoC copy
ROWS = ("core", "lane", "kind", "part", "idx")   # a map table's written rows; zc/zl its unwritten lanes


class Maps:
    """Distinct gather maps, lowered per core, and the halo plan they imply.

    Per map, flat arrays over every (core, dst lane) the gather writes: kind (0 local, 1 halo, 3 zero), part, src
    lane or halo index. The halo of core i lists the remote cells any map reads on i, ordered by (owner, cell)."""

    def __init__(self, prog, lay, space=None):
        self.prog, self.lay = prog, lay
        self.space = prog.space if space is None else space
        self.key2id, self.maps, self.lanes = {}, [], []
        self._aid2id, self._aid_refs, self._dig_cache = {}, [], {}
        self.group = None   # cores per chip on a mesh of chips (Machine(chip_cores=))
        self.cores = None   # (lo, hi): finish builds the tables of these cores only

    def map_of(self, dst_space, parts, lanes=None):
        """lanes: a register narrower than its space (--sliced) takes only its first `lanes` lanes on each core."""
        akey = (dst_space.name, lanes) + tuple((self.space[s].name, _aid(d), _aid(p)) for s, d, p in parts)
        mid = self._aid2id.get(akey)
        if mid is not None:
            return mid
        raw_parts = parts
        if lanes is not None:
            ln = self.lay.lane[dst_space.name]
            sliced = []
            for s, d, p in parts:
                da = np.asarray(d)
                sel = ln[da] < lanes
                sliced.append((s, da[sel], np.asarray(p)[sel]))
            parts = sliced

        dig_cache = self._dig_cache
        from .. import _native
        def _dig(a):
            if isinstance(a, np.ndarray):
                ak = _aid(a)
                v = dig_cache.get(ak)
                if v is not None:
                    return v
                ac = np.ascontiguousarray(a)
                v = (ac.shape, ac.dtype.str, _native.hash128(ac))
                dig_cache[ak] = v
                self._aid_refs.append(a)
                return v
            a = np.ascontiguousarray(a)
            return (a.shape, a.dtype.str, _native.hash128(a))

        key = (dst_space.name, lanes) + tuple((self.space[s].name, _dig(d), _dig(p)) for s, d, p in parts)
        mid = self.key2id.get(key)
        if mid is None:
            mid = len(self.maps)
            self.key2id[key] = mid
            self.maps.append((dst_space, [(self.space[s], np.asarray(d), np.asarray(p)) for s, d, p in parts]))
            self.lanes.append(lanes)
        self._aid2id[akey] = mid
        self._aid_refs.append(raw_parts)
        return mid

    def finish(self, hrun=False, workers=1):
        self.key2id.clear()
        self._aid2id.clear()
        self._aid_refs.clear()
        self._dig_cache.clear()
        lay, P = self.lay, self.lay.P
        cells = self.prog.cells.name
        rem_pairs = defaultdict(list)

        from .. import _native
        has_native = _native.get_lib() is not None

        def _prep_map(mid):
            dsp, parts = self.maps[mid]
            for ssp, _, _ in parts:
                assert ssp is not SCALAR, "scalar gather source"
            own_d = lay.owner[dsp.name]
            if has_native:
                nat = _native.maps_prep_one(
                    dsp.n, [(d, p) for _, d, p in parts], own_d,
                    [lay.owner[ssp.name] for ssp, _, _ in parts],
                )
                if nat is not None:
                    rows, rems = nat
                    lrem = defaultdict(list)
                    for k, rem in enumerate(rems):
                        if rem is not None:
                            lrem[parts[k][0].name].append(rem)
                    return (dsp, rows), lrem
            n = dsp.n
            which = np.full(n, -1, np.int16 if len(parts) < 32767 else np.int32)
            src = np.zeros(n, np.int32)
            for k, (ssp, d, p) in enumerate(parts):
                which[d] = k
                src[d] = p
            rows, lrem = [], defaultdict(list)
            for k, (ssp, _, _) in enumerate(parts):
                e = np.nonzero(which == k)[0]
                so = lay.owner[ssp.name][src[e]]
                loc = so == own_d[e]
                if not loc.all():
                    rem = e[~loc]
                    lrem[ssp.name].append((own_d[rem].astype(np.int64) << 32) | src[rem].astype(np.int64))
                rows.append((k, e.astype(np.int32), loc, src[e].astype(np.int32)))
            del which, src      # each row keeps its own sources: the unwritten lanes are the elements no row names
            return (dsp, rows), lrem

        nm = len(self.maps)
        pool = _rcb_pool(min(workers, nm)) if (workers > 1 and nm > 1) else None
        if pool is not None and not has_native:
            prep_res = list(pool.map(_prep_map, range(nm)))
        else:
            prep_res = [_prep_map(mid) for mid in range(nm)]
        self.flat = []
        for flat_m, lrem in prep_res:
            self.flat.append(flat_m)
            for sp_name, arrs in lrem.items():
                rem_pairs[sp_name].extend(arrs)
        del prep_res

        def _remote_for(name):
            plist = rem_pairs.get(name)
            if not plist:
                return [np.zeros(0, np.int64) for _ in range(P)]
            arr = plist[0] if len(plist) == 1 else np.concatenate(plist)
            if pool is not None and len(arr) >= 65536 and P >= 8:
                nw_u = min(workers, 4)
                step = -(-P // nw_u)
                lo_keys = [np.int64(b * step) << 32 for b in range(nw_u)]
                hi_keys = [np.int64(min((b + 1) * step, P)) << 32 for b in range(nw_u)]

                def _uniq_bucket(b):
                    sub = arr[(arr >= lo_keys[b]) & (arr < hi_keys[b])]
                    return np.unique(sub) if len(sub) else np.empty(0, np.int64)

                parts = list(pool.map(_uniq_bucket, range(nw_u)))
                u = np.concatenate(parts) if len(parts) > 1 else parts[0]
            else:
                u = np.unique(arr)
            owners = (u >> 32).astype(np.int32)
            srcs = (u & 0xFFFFFFFF).astype(np.int64)
            sp = np.searchsorted(owners, np.arange(P + 1))
            return [srcs[sp[i]:sp[i + 1]] for i in range(P)]

        # halo layout: plan 0 is the cell space (the only plan of a one-space program, encoded as before), plan q > 0
        # one per other space read across cores. A plan has its own receive lists, senders and halo slots.
        assert not (hrun and self.group), "hrun is single-chip only (its gap lanes break the 16-B sender-chip groups)"
        other = sorted(nm for nm in rem_pairs if nm != cells)
        self.plans = [self._plan(cells, _remote_for(cells), hrun)] + [self._plan(nm, _remote_for(nm), False) for nm in other]
        self.plan_of = {pl["space"]: q for q, pl in enumerate(self.plans)}
        pl = self.plans[0]
        self.halo_cells, self.pos = pl["cells"], pl["posa"]
        self._halo_pos = pl["pos"]
        self.hlanes, self.hstart = pl["hlanes"], pl["hstart"]
        # receive words a slot of plan q needs: its widest core's halo (a coarse level's halo is far narrower than the
        # cells'; one hmax for every slot was most of the halo buffer on the multigrid builds)
        self.hmax_q = [pl["hmax"] for pl in self.plans]
        self.hmax = max(self.hmax_q)
        # per map: arrays over all written (core, lane): core, lane, kind, part, idx
        # cores=(lo, hi) builds rows for those cores only (a chip of a mesh lowered on its own: the same rows, in the
        # same order, as building all and selecting)
        lo, hi = self.cores or (0, P)
        assert P < 1 << 15
        cat = lambda xs, t: (xs[0].astype(t, copy=False) if len(xs) == 1 else np.concatenate(xs).astype(t, copy=False)) if xs else np.zeros(0, t)

        _empty_lk = np.empty(0, np.int64)
        _empty_lv = np.empty(0, np.int32)

        def _build_tab(m):
            (dsp, rows), self.flat[m] = self.flat[m], None     # freed as the tables grow
            own_d, lane_d = lay.owner[dsp.name], lay.lane[dsp.name]
            parts_m = self.maps[m][1]
            if has_native:
                ssp_lanes, lks, lvs = [], [], []
                for k in range(len(parts_m)):
                    ssp = parts_m[k][0]
                    ssp_lanes.append(lay.lane[ssp.name])
                    q_pl = self.plan_of.get(ssp.name)
                    if q_pl is not None:
                        pl_s = self.plans[q_pl]
                        lks.append(pl_s["lookup_k"])
                        lvs.append(pl_s["lookup_v"])
                    else:
                        lks.append(_empty_lk)
                        lvs.append(_empty_lv)
                nat = _native.maps_build_tab_one(
                    dsp.n, own_d, lane_d, self.cores, self.lanes[m], rows, ssp_lanes, lks, lvs,
                )
                if nat is not None:
                    return nat
            unw = np.ones(dsp.n, bool)
            C, L, K, Pt, I = [], [], [], [], []
            for k, e, loc, se in rows:
                unw[e] = False
                if self.cores:
                    sel = (own_d[e] >= lo) & (own_d[e] < hi)
                    e, loc, se = e[sel], loc[sel], se[sel]
                ssp = parts_m[k][0]
                C.append(own_d[e]); L.append(lane_d[e]); Pt.append(np.full(len(e), k, np.int16))
                K.append(np.where(loc, np.int8(0), np.int8(1)))
                idx = lay.lane[ssp.name][se].copy()
                if not loc.all():
                    pl_s = self.plans[self.plan_of[ssp.name]]
                    rem = np.nonzero(~loc)[0]
                    q = (own_d[e[rem]].astype(np.int64) << 32) | se[rem].astype(np.int64)
                    idx[rem] = pl_s["lookup_v"][np.searchsorted(pl_s["lookup_k"], q)]
                I.append(idx)
            z = np.nonzero(unw)[0]
            if self.lanes[m] is not None:
                z = z[lane_d[z] < self.lanes[m]]
            if self.cores:
                z = z[(own_d[z] >= lo) & (own_d[z] < hi)]
            del unw
            # narrow rows (15 B, was 40 B in int64): readers compare, index and subtract; Encoded widens before packing.
            # Unwritten lanes (kind 3, most rows of the multigrid maps) are only (zc, zl): core and lane, 4 B a row.
            zt = np.uint16 if len(z) == 0 or lane_d[z].max() < 1 << 16 else np.uint32   # > 65,536 lanes: encode.WIDE
            return dict(core=cat(C, np.int32), lane=cat(L, np.int32), kind=cat(K, np.int8),
                        part=cat(Pt, np.int16), idx=cat(I, np.int32), zc=own_d[z].astype(np.int16),
                        zl=lane_d[z].astype(zt), nparts=len(parts_m))

        if pool is not None and not has_native:
            self.tab = list(pool.map(_build_tab, range(nm)))
        else:
            self.tab = [_build_tab(m) for m in range(nm)]
        self.flat = None
        pl = self.plans[0]
        self.send, self.recv_off, self.senders, self.receivers = pl["send"], pl["recv_off"], pl["senders"], pl["receivers"]

    @property
    def halo_pos(self):
        if self._halo_pos is None:
            self._halo_pos = [dict(zip(h.tolist(), q.tolist())) for h, q in zip(self.halo_cells, self.pos)]
            self.plans[0]["pos"] = self._halo_pos
        return self._halo_pos

    def _plan(self, name, remote, hrun):
        """Halo plan of one space: per receiver core i its remote elements grouped by sender, each group in the
        sender's lane order (a face row the sender holds as consecutive lanes lands in consecutive halo slots, so the
        send and the receiver's patch can move it as one run), and the send lists sender j -> receiver i: (j's lanes,
        i's halo position). With chips (group = cores per chip) every sender chip's run starts on a 16-B boundary,
        where a fabric write of the run lands."""
        lay, P = self.lay, self.lay.P
        own, lc = lay.owner[name], lay.lane[name]
        hc = []
        for r in remote:
            a = np.asarray(r, np.int64) if isinstance(r, np.ndarray) else np.fromiter(r, np.int64, len(r))
            hc.append(a[np.lexsort((lc[a], own[a]))] if len(a) else a)
        posa = []
        for h in hc:
            nh = len(h)
            q = np.arange(nh)
            if self.group and nh:
                ch = own[h] // self.group
                trans = np.flatnonzero(ch[1:] != ch[:-1]) + 1
                if len(trans):
                    gap = np.zeros(nh, np.int64)
                    k = 0
                    for idx_t, t in enumerate(trans.tolist()):
                        k = -(-(t + k) // 4) * 4 - t
                        end = int(trans[idx_t + 1]) if idx_t + 1 < len(trans) else nh
                        gap[t:end] = k
                    q = q + gap
            posa.append(q)
        pos = [dict(zip(h.tolist(), q.tolist())) for h, q in zip(hc, posa)] if hrun else None
        # hrun: a run of >= HRUN consecutive sender lanes starts at a halo position equal to its first lane mod 4 (the
        # sender also sends the lanes just before it into the gap), so a receiver whose destination lanes agree mod 4
        # moves the run with one NoC copy (16-byte agreement); hmax rounds up to 4 words
        hlanes, hstart = [None] * P, [None] * P
        if hrun:
            for i, h in enumerate(hc):
                lanes, ps, st = [], {}, {}
                o, l = own[h].tolist(), lc[h].tolist()
                k = 0
                while k < len(h):
                    j = o[k]
                    if k == 0 or o[k - 1] != j:
                        st[j] = len(lanes)
                    e = k + 1
                    while e < len(h) and o[e] == j and l[e] == l[e - 1] + 1:
                        e += 1
                    if e - k >= HRUN:
                        g = (l[k] - len(lanes)) % 4
                        lanes += [max(l[k] - g + q, 0) for q in range(g)]
                    for c, x in zip(h[k:e].tolist(), l[k:e]):
                        ps[c] = len(lanes)
                        lanes.append(x)
                    k = e
                pos[i], hlanes[i], hstart[i] = ps, lanes, st
        hmax = max(1, max((len(x) if x is not None else (int(q[-1]) + 1 if len(q) else 0)
                           for x, q in zip(hlanes, posa)), default=0))
        if hrun or self.group:   # 16-B granules: hrun's aligned runs, the fabric writes of sender-chip groups
            hmax = -(-hmax // 4) * 4
        send = defaultdict(list)   # (j, i) -> lanes
        recv_off = {}
        for i, h in enumerate(hc):
            if not len(h):
                continue
            oh = own[h]
            cuts = np.flatnonzero(oh[1:] != oh[:-1]) + 1
            starts = np.r_[0, cuts]
            ends = np.r_[cuts, len(h)]
            if hlanes[i] is None:
                lch = lc[h]
                pi = posa[i]
                for s0, e0 in zip(starts.tolist(), ends.tolist()):
                    j = int(oh[s0])
                    send[(j, i)] = lch[s0:e0]
                    recv_off[(j, i)] = int(pi[s0])
            else:   # hrun: the group spans its first cell's position to its last one's, gap lanes included
                for s0, e0 in zip(starts.tolist(), ends.tolist()):
                    j = int(oh[s0])
                    a, b = hstart[i][j], pos[i][int(h[e0 - 1])]
                    send[(j, i)] = np.asarray(hlanes[i][a:b + 1], np.int64)
                    recv_off[(j, i)] = a
        senders, receivers = defaultdict(list), defaultdict(list)
        for (j, i) in send:
            senders[i].append(j)
            receivers[j].append(i)
        lk, lv = [], []
        for i, h in enumerate(hc):
            if len(h):
                lk.append((np.int64(i) << 32) | h)
                lv.append(np.array([pos[i][int(c)] for c in h], np.int32) if hrun else posa[i].astype(np.int32))
        if lk:
            lookup_k, lookup_v = np.concatenate(lk), np.concatenate(lv)
            o = np.argsort(lookup_k)
            lookup_k, lookup_v = lookup_k[o], lookup_v[o]
        else:
            lookup_k, lookup_v = np.zeros(0, np.int64), np.zeros(0, np.int32)
        return dict(space=name, cells=hc, pos=pos, posa=posa, hlanes=hlanes, hstart=hstart, hmax=hmax, send=send,
                    recv_off=recv_off, senders=senders, receivers=receivers, lookup_k=lookup_k, lookup_v=lookup_v)

    @staticmethod
    def drop(t, cover=None):
        """Table t without the rows `cover` selects (a mask over the written rows), or without its unwritten lanes."""
        if cover is None:
            return dict(t, zc=np.zeros(0, t["zc"].dtype), zl=np.zeros(0, t["zl"].dtype))   # not [:0]: a view keeps its base
        return {key: (v[~cover] if key in ROWS else v) for key, v in t.items()}

    def needs_halo(self, mid):
        t = self.tab[mid]
        cache = getattr(self, "_needs_halo_cache", None)
        if cache is None:
            cache = self._needs_halo_cache = {}
        key = (mid, id(t["kind"]), id(t["part"]))
        res = cache.get(key)
        if res is None:
            res = frozenset(t["part"][t["kind"] == 1].tolist())
            cache[key] = res
        return set(res)


# =================================================================================================================
# fusion of elementwise runs into Dest blocks
# =================================================================================================================
class _Fuser:
    """Turns a run of ew/copy IR instructions into blocks. Values are registers (an IR register's value does not
    outlive its redefinition, so a register names one value at a time)."""

    def __init__(self, run, live_after, imm, nslot=NSLOT, stacks=None):
        self.run, self.live_after, self.imm, self.nslot, self.stacks = run, live_after, imm, nslot, stacks or {}
        self.uses = defaultdict(list)       # reg -> positions that read it
        self.defpos = defaultdict(list)
        for k, ins in enumerate(run):
            for a in (ins[3:] if ins[0] == "ew" else () if ins[0] == "bcast" else ins[2:3]):
                self.uses[a].append(k)
            self.defpos[ins[1]].append(k)
        self.blocks = []
        self._new()

    def _new(self):
        self.slot = [None] * self.nslot      # reg or ('imm', reg)
        self.dirty = set()
        self.uops, self.stores = [], []

    def used_after(self, r, k):
        """r's current value is read after position k (in the run, before r is redefined, or after the run)."""
        nrun = len(self.run)
        nd = self.defpos.get(r)
        if not nd:
            next_def = nrun
        elif len(nd) == 1:
            d0 = nd[0]
            next_def = d0 if k < d0 else nrun
        else:
            j = bisect.bisect_right(nd, k)
            next_def = nd[j] if j < len(nd) else nrun
        u = self.uses.get(r)
        if u:
            if len(u) == 1:
                u0 = u[0]
                if k < u0 <= next_def:
                    return True
            else:
                i = bisect.bisect_right(u, k)
                if i < len(u) and u[i] <= next_def:
                    return True
        return next_def == nrun and r in self.live_after

    def _end(self, k):
        for s, r in enumerate(self.slot):
            if r is not None and r in self.dirty and self.used_after(r, k - 1):
                self.stores.append((s, r))
        if self.uops:
            if not any(u[0] in ("ld", "lds", "rvf") for u in self.uops):
                self.uops.insert(0, ("ld", self.nslot - 1, "__anchor__"))   # orders PACK after UNPACK's waits
            self.blocks.append(("blk", self.uops, self.stores))
        self._new()

    def _where(self, r):
        for s, x in enumerate(self.slot):
            if x == r:
                return s
        return None

    def _free_slots(self, k, keep):
        """Slots that may be overwritten now: empty, or clean values (or values dead after k) not in `keep`."""
        out = []
        for s, x in enumerate(self.slot):
            if x is None:
                out.append(s)
            elif x in keep:
                continue
            elif x not in self.dirty or not self.used_after(x, k):
                out.append(s)
        return out

    def _need(self, k, ins):
        if ins[0] == "bcast":   # read from L1 by rvf, not loaded
            return [], [], 1
        if ins[0] == "bsum":    # read from L1 by lds, accumulator + scratch when S > 1
            S_, _ = self.stacks[ins[2]]
            return [], [], (2 if S_ > 1 else 1)
        op = ins[0] == "ew" and ins[2]
        args = list(dict.fromkeys(ins[3:] if ins[0] == "ew" else ins[2:3]))
        missing = [a for a in args if self._where(a) is None]
        # can the output take an operand's slot?
        reuse = any(a == ins[1] or not self.used_after(a, k) for a in args)
        extra = 0
        if op == "pow":
            extra = 1
        return missing, args, (0 if reuse else 1) + extra

    def add(self, k, ins):
        if ins[0] == "bsum" and ins[2] in self.dirty:
            self._end(k)
        missing, args, nout = self._need(k, ins)
        free = self._free_slots(k, set(args))
        if len(missing) + nout > len(free):
            self._end(k)
            missing, args, nout = self._need(k, ins)
            free = self._free_slots(k, set(args))
            assert len(missing) + nout <= len(free), ins
        for a in missing:
            s = free.pop(0)
            if a in self.imm:
                self.uops.append(("fill", s, self.imm[a]))
            else:
                self.uops.append(("ld", s, a))
            self.slot[s] = a
            self.dirty.discard(a)
        sl = {a: self._where(a) for a in args}
        out = ins[1]
        # output slot: an operand that dies here, else a free slot
        dying = [a for a in args if a == out or not self.used_after(a, k)]

        def take_out():
            if dying:
                return sl[dying[0]]
            return free.pop(0)
        if ins[0] == "bcast":
            s = free.pop(0)
            self.uops.append(("rvf", s, ins[2]))
        elif ins[0] == "bsum":
            S_, w_ = self.stacks[ins[2]]
            s = free.pop(0)
            self.uops.append(("lds", s, ins[2], 0))
            if S_ > 1:
                t = free.pop(0)
                for j_ in range(1, S_):
                    self.uops.append(("lds", t, ins[2], j_ * w_))
                    self.uops.append(("op", "add", s, s, t))
                self.slot[t] = None
        elif ins[0] == "copy":
            a = ins[2]
            if dying:
                s = sl[a]
            else:
                s = free.pop(0)
                self.uops.append(("cpd", sl[a], s))
        else:
            op = ins[2]
            if op in BINARY:
                s = take_out()
                self.uops.append(("op", op, s, sl[ins[3]], sl[ins[4]]))
            elif op in CMP:
                s = take_out()
                self.uops.append(("op", "sub", s, sl[ins[3]], sl[ins[4]]))
                self.uops.append(("un", CMP[op], s))
            elif op == "where":
                s = take_out()
                self.uops.append(("op", "where", s, sl[ins[3]], sl[ins[4]], sl[ins[5]]))
            elif op in UNARY:
                a = ins[3]
                if dying:
                    s = sl[a]
                else:
                    s = free.pop(0)
                    self.uops.append(("cpd", sl[a], s))
                self.uops.append(("un", op, s))
            elif op == "pow":
                x, y = ins[3], ins[4]
                yv = self.imm.get(y)
                s = take_out() if x in dying else free.pop(0)
                if yv == 2.0:
                    self.uops.append(("op", "mul", s, sl[x], sl[x]))
                elif yv == 4.0:
                    self.uops.append(("op", "mul", s, sl[x], sl[x]))
                    self.uops.append(("op", "mul", s, s, s))
                elif yv == 0.5:
                    if s != sl[x]:
                        self.uops.append(("cpd", sl[x], s))
                    self.uops.append(("un", "sqrt", s))
                else:   # exp(y log x)
                    if s != sl[x]:
                        self.uops.append(("cpd", sl[x], s))
                    self.uops.append(("un", "log", s))
                    self.uops.append(("op", "mul", s, s, sl[y]))
                    self.uops.append(("un", "exp", s))
            else:
                raise NotImplementedError(op)
        # the output replaces whatever was in s
        self.slot[s] = out
        self.dirty.add(out)
        # an operand whose slot was taken is gone from Dest; other copies of `out` in Dest are stale
        for t, x in enumerate(self.slot):
            if t != s and x == out:
                self.slot[t] = None

    def finish(self):
        for k, ins in enumerate(self.run):
            self.add(k, ins)
        self._end(len(self.run))
        return self.blocks


# =================================================================================================================
# the lowering
# =================================================================================================================

def _block_deps(blks):
    """Uses, defs and predecessors of a run's blocks: read/write, write/read and write/write on every register."""
    n = len(blks)
    U = [set(_mir_uses(b)) - {"__anchor__"} for b in blks]
    D = [set(_mir_defs(b)) for b in blks]
    pred = [set() for _ in range(n)]
    lastw, reads = {}, defaultdict(list)
    for j in range(n):
        for r in U[j]:
            if r in lastw:
                pred[j].add(lastw[r])
        for r in D[j]:
            if r in lastw:
                pred[j].add(lastw[r])
            pred[j].update(reads[r])
        for r in U[j]:
            reads[r].append(j)
        for r in D[j]:
            lastw[r], reads[r] = j, []
    return U, D, pred


def _dfs_order(blks, rev=False):
    """Post-order depth-first walk from the run's sinks: each block follows right after the values it needs, so an
    accumulator chain is emitted term by term and a term's inputs die before the next term's are made."""
    n = len(blks)
    _, _, pred = _block_deps(blks)
    hassucc = {i for p in pred for i in p}
    seen, out = set(), []
    for root in [j for j in range(n) if j not in hassucc] + list(range(n)):
        stack = [(root, False)]
        while stack:
            j, done = stack.pop()
            if done:
                out.append(j)
                continue
            if j in seen:
                continue
            seen.add(j)
            stack.append((j, True))
            # push in reverse so preds are visited in the order the recursive walk visits them
            stack += [(i, False) for i in sorted(pred[j], reverse=not rev) if i not in seen]
    return [blks[j] for j in out]

_MOVABLE = ("ew", "gather", "reduce", "copy", "bsum")


def _lsched(code, space, log=print):
    """Reorder each straight-line run of ew/gather/reduce/copy/bsum to cut the peak number of live vector registers.
    The trace emits numpy's whole-array order (all S gathers of an ELL product, then all S products, then the sums),
    so every slot's term is live at once; a post-order walk from the run's sinks finishes one term into the
    accumulator before making the next. Same instructions on the same registers, only reordered under RAW/WAR/WAW,
    so results are bit-identical. Per run, keeps the order (original, walk, reversed walk) with the lowest peak."""
    n = len(code)
    is_vec = [sp is not SCALAR for sp in space]
    reg_list, reg_id, ud_all, lout_b = _ir_live_outs_bits(code, strong=False)
    vec_mask = 0
    for ri, r in enumerate(reg_list):
        if is_vec[r]:
            vec_mask |= 1 << ri
    out, i, nrun, p0, p1 = [], 0, 0, 0, 0
    while i < n:
        if code[i][0] not in _MOVABLE:
            out.append(code[i]); i += 1
            continue
        j = i
        while j < n and code[j][0] in _MOVABLE:
            j += 1
        blk = code[i:j]
        live_b = lout_b[j - 1] & vec_mask
        nb = j - i
        # Precompute bitmask (vec_use_mask, def_mask) per instruction in blk
        um_b = [0] * nb
        dm_b = [0] * nb
        ud_b = ud_all[i:j]
        for k, (u, d) in enumerate(ud_b):
            mu = 0
            for r in u:
                if is_vec[r]:
                    mu |= 1 << reg_id[r]
            md = 0
            for r in d:
                md |= 1 << reg_id[r]
            um_b[k] = mu
            dm_b[k] = md

        def peak_idx(order_idx):
            L = live_b
            m = L.bit_count()
            for k in reversed(order_idx):
                L = (L & ~dm_b[k]) | um_b[k]
                c = L.bit_count()
                if c > m:
                    m = c
            return m

        best, pb = blk, peak_idx(range(nb))
        q0 = pb
        def _gmap(ins):
            return tuple((id(c), id(p)) for _, c, p in ins[2]) if ins[0] == "gather" else None
        paired = _multi() and any(_gmap(blk[k]) is not None and _gmap(blk[k]) == _gmap(blk[k + 1])
                     for k in range(nb - 1))
        if nb > 2 and not paired:
            pred, lastw, reads = [set() for _ in range(nb)], {}, defaultdict(list)
            for k, (u, d) in enumerate(ud_b):
                for r in u:
                    if r in lastw:
                        pred[k].add(lastw[r])
                for r in d:
                    if r in lastw:
                        pred[k].add(lastw[r])
                    pred[k].update(reads[r])
                for r in u:
                    reads[r].append(k)
                for r in d:
                    lastw[r], reads[r] = k, []
            hassucc = {a for p in pred for a in p}
            for rev in (False, True):
                seen, o = set(), []
                for root in [k for k in range(nb) if k not in hassucc] + list(range(nb)):
                    stack = [(root, False)]
                    while stack:
                        k, done = stack.pop()
                        if done:
                            o.append(k)
                            continue
                        if k in seen:
                            continue
                        seen.add(k)
                        stack.append((k, True))
                        stack += [(a, False) for a in sorted(pred[k], reverse=not rev) if a not in seen]
                pc = peak_idx(o)
                if pc < pb:
                    best, pb = [blk[k] for k in o], pc
        nrun, p0, p1 = nrun + 1, max(p0, q0), max(p1, pb)
        out += best
        i = j
    log(f"lsched: {nrun} runs, peak live vectors {p0} -> {p1}")
    return out


def face_counts(mesh):
    """Faces of every cell, boundary faces included: the cell's ELL row length (ttfluid.solver.ell.Ell)."""
    nI = mesh.nInternalFaces
    return np.bincount(np.concatenate([mesh.owner[:nI], mesh.neighbour] + [p.faceCells for p in mesh.patches]),
                       minlength=mesh.nCells)


def rcm_rank(owner, faces, P):
    """Rank of every cell in the reverse Cuthill-McKee order of its core's cell graph (the faces inside the core). Face
    neighbours then sit a cross-section of the core apart, a few tiles, where the mesher's cell index puts the
    children of a refined cell anywhere on the core."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    from .. import _native
    fo, fn = (np.asarray(f, np.int64) for f in faces)
    nat = _native.rcm_group_edges(owner, fo, fn, P)
    rank = np.empty(len(owner), np.int64)
    if nat is not None:
        cell_start, cells, edge_start, ea, eb = nat

        def _one_nat(i):
            c0, c1 = int(cell_start[i]), int(cell_start[i + 1])
            ni = c1 - c0
            if ni == 0:
                return
            e0, e1 = int(edge_start[i]), int(edge_start[i + 1])
            a, b = ea[e0:e1], eb[e0:e1]
            A = csr_matrix((np.ones(2 * len(a), np.int8), (np.r_[a, b], np.r_[b, a])), shape=(ni, ni))
            rank[cells[c0:c1][reverse_cuthill_mckee(A, symmetric_mode=True)]] = np.arange(ni)

        nw = min(_rcb_workers(), P)
        if nw > 1 and P > 1 and len(owner) >= 16384:
            list(_rcb_pool(nw).map(_one_nat, range(P)))
        else:
            for i in range(P):
                _one_nat(i)
        return rank
    inner = owner[fo] == owner[fn]
    fo, fn = fo[inner], fn[inner]
    by = np.argsort(owner[fo], kind="stable")
    fo, fn = fo[by], fn[by]
    fstart = np.searchsorted(owner[fo], np.arange(P + 1))
    cells = np.argsort(owner, kind="stable")
    cnt = np.bincount(owner, minlength=P)
    start = np.cumsum(cnt) - cnt
    loc = np.empty(len(owner), np.int64)
    loc[cells] = np.arange(len(owner)) - np.repeat(start, cnt)
    for i in range(P):
        a, b = loc[fo[fstart[i]:fstart[i + 1]]], loc[fn[fstart[i]:fstart[i + 1]]]
        A = csr_matrix((np.ones(2 * len(a), np.int8), (np.r_[a, b], np.r_[b, a])), shape=(cnt[i], cnt[i]))
        rank[cells[start[i]:start[i] + cnt[i]][reverse_cuthill_mckee(A, symmetric_mode=True)]] = np.arange(cnt[i])
    return rank


def box_rank(owner, mesh, P, per_piece=False):
    """Rank of every cell in the lattice order of its core (lattice.box_order): the hexes of one refinement level in
    index order of the octree lattice. With per_piece=False (--order box) one axis runs fastest on every core; with
    per_piece=True (--order boxu, unquartered, for --tabrun run-copy) each piece picks its own fastest axis.
    The cells on no lattice (refinement interfaces, the snapped layer) follow in rcm_rank's order."""
    from .lattice import box_order, pieces, rows8
    from .. import _native
    nI = mesh.nInternalFaces
    fo, fn = mesh_faces(mesh)
    bc = [p.faceCells for p in mesh.patches]
    tie = rcm_rank(owner, (fo, fn), P)
    nat = _native.box_rank(owner, fo, fn, bc, mesh.Sf[:nI], [p.Sf for p in mesh.patches], P, per_piece, tie)
    if nat is not None:
        return nat
    row = np.concatenate([fo, fn] + bc).astype(np.int64)
    oth = np.concatenate([fn, fo] + [np.full(len(b), -1) for b in bc]).astype(np.int64)
    out = np.concatenate([mesh.Sf[:nI], -mesh.Sf[:nI]] + [p.Sf for p in mesh.patches])
    ax = np.argmax(np.abs(out), axis=1)
    dc = 2 * ax + (out[np.arange(len(ax)), ax] > 0)
    del out
    fc = np.bincount(row, minlength=len(owner))
    by = np.argsort(owner[row], kind="stable")
    row, oth, dc = row[by], oth[by], dc[by]
    estart = np.searchsorted(owner[row], np.arange(P + 1))
    cells = np.argsort(owner, kind="stable")
    cnt = np.bincount(owner, minlength=P)
    start = np.cumsum(cnt) - cnt
    loc = np.empty(len(owner), np.int64)
    loc[cells] = np.arange(len(owner)) - np.repeat(start, cnt)
    rank = np.empty(len(owner), np.int64)

    def _lat_one(i):
        e, c = slice(estart[i], estart[i + 1]), cells[start[i]:start[i] + cnt[i]]
        inside = (oth[e] >= 0) & (owner[oth[e]] == i)
        _, comp, xyz, size, _, _ = pieces(cnt[i], loc[row[e]], np.where(inside, loc[oth[e]], 0), inside, dc[e], fc[c])
        r8 = None if per_piece else rows8(comp, xyz, len(size)).sum(0)
        return (c, comp, xyz, size), r8

    nw = min(_rcb_workers(), P)
    if nw > 1 and P > 1 and len(owner) >= 16384:
        res = list(_rcb_pool(nw).map(_lat_one, range(P)))
    else:
        res = [_lat_one(i) for i in range(P)]
    lat = [x[0] for x in res]
    rows = np.zeros(3, np.int64)
    if not per_piece:
        for _, r8 in res:
            rows += r8
    fast = None if per_piece else "xyz"[int(rows.argmax())]

    def _ord_one(item):
        c, comp, xyz, size = item
        rank[c] = box_order(comp, xyz, size, tie[c], fast)

    if nw > 1 and P > 1 and len(owner) >= 16384:
        list(_rcb_pool(nw).map(_ord_one, lat))
    else:
        for item in lat:
            _ord_one(item)
    return rank


def export_key(owner, fo, fn):
    """Per cell 0 if no other core reads it through a face, else a positive key that sorts cells by their receiver
    set (the cores owning their face neighbours, ascending; sets compare lexicographically, the first D receivers
    count). sliced_lanes(hkey=) then puts a core's exported cells behind its interior ones inside each face-count
    class, grouped by receiver, so a halo send list is a few long runs instead of one run per two lanes."""
    owner = np.asarray(owner, np.int64)
    fo, fn = np.asarray(fo, np.int64), np.asarray(fn, np.int64)
    a, b = owner[fo], owner[fn]
    x = a != b
    key = np.zeros(len(owner), np.int64)
    if not x.any():
        return key
    B = int(owner.max()) + 2
    D = max(1, min(7, int(62 // np.log2(B))))
    pr = np.unique(np.r_[fo[x], fn[x]] * B + np.r_[b[x], a[x]])     # (cell, receiver), by cell then receiver
    c, r = pr // B, pr % B
    first = np.r_[True, c[1:] != c[:-1]]
    j = np.arange(len(c)) - np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))   # the receiver's rank in its cell's set
    k = j < D
    np.add.at(key, c[k], (r[k] + 1) * B ** (D - 1 - j[k]))
    return key


def halo_runs(send):
    """(words, runs, words in runs of 16 or more) of a halo plan's send lists {(sender, receiver): lanes}."""
    w = n = big = 0
    for lanes in send.values():
        q = np.asarray(lanes, np.int64)
        if not len(q):
            continue
        h = np.flatnonzero(np.r_[True, np.diff(q) != 1])
        L = np.diff(np.r_[h, len(q)])
        w, n, big = w + len(q), n + len(L), big + int(L[L >= 16].sum())
    return w, n, big


def sliced_lanes(owner, counts, P, Q=0, banded=None, hkey=None):
    """Lanes of a partition with every core's cells sorted by face count, widest first (then by index): ELL slot k's
    real entries are then lanes [0, n_k) of each core, n_k = the core's cells with more than k faces. Q > 0 (layout
    rcbq<Q>): each run of equal face count is quarter-interleaved within itself (_quarter), so index neighbours are a
    4-lane shift and the [0, n_k) sets do not change.
    banded = (L, rank), --order rcm/box/boxu: cells by slot class instead (L[count - 1], fewest first), then by rank.
    hkey (export_key): inside a class cells sort by hkey before their index."""
    if Q == 0:
        from .. import _native
        if banded is not None:
            kc = np.asarray(banded[0])[counts - 1]
            nat = _native.sliced_lanes(owner, kc, P, hkey=hkey, tie=banded[1])
        else:
            nat = _native.sliced_lanes(owner, -np.asarray(counts, np.int64), P, hkey=hkey, tie=None)
        if nat is not None:
            return nat
    lane = np.zeros(len(owner), np.int64)
    if banded is not None:
        counts = np.asarray(banded[0])[counts - 1]
        order = np.lexsort((banded[1], counts, owner) if hkey is None else (banded[1], hkey, counts, owner))
    else:
        order = np.lexsort((np.arange(len(owner)), -counts, owner) if hkey is None else (np.arange(len(owner)), hkey, -counts, owner))
    cnt = np.bincount(owner, minlength=P)
    pos = np.arange(len(owner)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    if Q:
        key = owner[order] * (counts.max() + 1) + counts[order]
        start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        run = np.diff(np.r_[start, len(order)])
        m = np.arange(len(order)) - np.repeat(start, run)
        pos = pos - m + _quarter(m, np.repeat(run, run), Q)
    lane[order] = pos
    return lane


def gmax(x):
    """A count over the whole mesh (lower/spmd.py: the maximum over every chip's process)."""
    return x


def gmin(x):
    """A count over the whole mesh (lower/spmd.py: the minimum over every chip's process)."""
    return x


def gall(x):
    """A boolean over the whole mesh (lower/spmd.py: logical AND over every chip's process)."""
    return bool(x)


def slot_extents(code, space, cells, slotfold, L, T, extra=None):
    """Tiles of each sliced space's register the program reads (backward, flow-insensitive, to a fixed point).

    Every read needs the whole vector except the slot operand of step k of a fold over ELL slots (slotfold), which
    needs only the first L[k] tiles: the rows with a k-th slot, under widest-first lanes. Its other lanes are ELL
    padding, neutral to the fold. A register no one reads needs 0."""
    L_map = {cells.name: (L, T)}
    if extra:
        L_map.update(extra)
    D = {}

    def need(r, t):
        if isinstance(r, int) and space[r].name in L_map and D.get(r, 0) < t:
            D[r] = t
            return True
        return False
    changed = True
    while changed:
        changed = False
        for ins in reversed(code):
            op = ins[0]
            if op in ("ew", "copy"):
                d = ins[1]
                dn = space[d].name
                t = D.get(d, 0) if dn in L_map else None
                sk = slotfold.get(d) if op == "ew" else None
                if isinstance(sk, tuple):
                    sn, k = sk
                elif sk is not None:
                    sn, k = cells.name, sk
                else:
                    sn, k = None, None
                for i, a in enumerate(ins[3:] if op == "ew" else ins[2:3]):
                    if isinstance(a, int) and space[a].name in L_map:
                        sp_L, sp_T = L_map[space[a].name]
                        ta = t if dn == space[a].name else sp_T
                        changed |= need(a, min(ta, sp_L[k]) if k is not None and i == 1 and space[a].name == sn else ta)
            else:
                for a in _uses_defs(ins)[0]:
                    if isinstance(a, int) and space[a].name in L_map:
                        changed |= need(a, L_map[space[a].name][1])
                if op == "state" and isinstance(ins[1], int) and space[ins[1]].name in L_map:
                    changed |= need(ins[1], L_map[space[ins[1]].name][1])
    return D


def _dram_stride(n):
    """Pad per-core DRAM page stride so gcd(n, 24) == 1 (coprime to 8 BH and 12 WH DRAM banks)."""
    if n <= 1:
        return n
    while n % 2 == 0 or n % 3 == 0:
        n += 1
    return n


class Machine:
    def __init__(self, prog, mesh, P, nslot=NSLOT, log=print, layout="rcb", tiles=None, l1_vec=None, fuse=False, scratch_cap=32,
                 span_homes=False, hoist=False, cap_min=False, sched=False, amg_vec=False, ptiles=False, bcast_run=False, joint_red=False, fold1=False,
                 gsplit=False, fusepart=False, bgather=False, wplace=False, mad=False, bscal=False, hsplit=False, bloc=0, hrun=False, chip_cores=None, red2=None, chip_line=False, redm=False, red2_joint=False, pseg=False, dedup=False, narrow=False, lsched=False, sliced=False, cse_ir=False, hlate=False, hre=0, span=0, lsplit=False, order="index", hpack=False, gsmin=0.0, gbatch=False, tdefer=False, kfold=False, deadpass=False, deadpass_broken=0, workers=1, owner=None, zero_tiles=False):
        self.workers = max(1, int(workers))
        self.zero_tiles, self.ztiles = zero_tiles, []
        self._passed_owner = owner
        # two-stage reductions: fold the chip's partials, then the K chip sums. Needed when K * P partials do not fit
        # one fold tile, and the default from 8 chips (r13 2x4: 520.3 vs 546.9 ms/it). Joint sums ride both stages.
        self.red2 = bool(chip_cores) and ((P > LANES or P >= 8 * chip_cores) if red2 is None else red2)
        # redm: move independent sums next to each other first (_adjacent_reduces), then joint_red groups them
        # (red2_joint: joint sums on both stages of a two-stage reduction too; off until graded on a device)
        joint_red = (joint_red or redm) and (red2_joint or not self.red2)
        self.redm = joint_red
        self.prog, self.P, self.nslot, self.bcast_run, self.joint_red = prog, P, nslot, bcast_run, joint_red
        self.fold1, self.gsplit, self.fusepart, self._log = fold1, gsplit, fusepart, log
        self.bgather, self.bloc, self.hrun = bgather, bloc, hrun
        self.bscal = bscal
        self.hsplit = hsplit   # NCRISC copies and sends the second half of each halo (vm_ncrisc N_HALO)
        assert not (hsplit and chip_cores), "hsplit is single-chip only (the gateway path sends from BRISC)"
        self.wplace = wplace
        self.hlate = hlate     # a halo goes out right before its first gather, not after its source's last write
        self.hre = hre         # >0: a halo last read more than hre MIR back is sent again, not held in its slot
        self.pseg = pseg
        self.gsmin = float(gsmin)   # _split_gathers: least share of a map's values its shift must cover to split it
        self.gbatch = bool(gbatch)
        self.tdefer = bool(tdefer)  # _segments: defer narrow (nt < cur_nt) outer blocks/split-gathers to post so full-width runs fuse
        # kfold: a constant page holding one bit pattern is not streamed; the reader and compute read a per-core table
        # of 2-bit codes in kfold_tiles extra arena tiles from kfold_tile on (encode.py kfold_table, _kfold below)
        self.kfold, self.kfold_tile, self.kfold_tiles = kfold, None, 0
        # deadpass: exact two-range cell_mask split + whole-pass live-tile bitmap in dp_tiles arena tiles from dp_tile on
        self.deadpass, self.deadpass_broken = bool(deadpass), int(deadpass_broken)
        self.dp_tile, self.dp_tiles, self.mask_split_n, self.mask_split_broke = None, 0, 0, None
        self.narrow_on, self.narrow, self.narrow_slot, self.pre_h, self.narrow_home = narrow, set(), {}, {}, set()   # narrow: bf16 DRAM pages for eligible constants (_narrow)
        self.coff, self.cpages, self.hpages, self.dslots = {}, 0, 0, []
        self.F = prog.dtype.type
        # constants are preloaded: hoist their definitions (the trace emits them where first used, maybe in a loop)
        space = list(prog.space)
        pre = [i for i in prog.code if i[0] in ("const", "imm", "state")]
        code = pre + [i for i in prog.code if i[0] not in ("const", "imm", "state")]
        code = fold_constants(code, space, prog.dtype)
        cse_lv = int(cse_ir)
        if cse_lv:
            n0 = len(code)
            code = cse(code, content=cse_lv >= 2, cfg=cse_lv >= 3)[0]
            tag = " (cfg + content)" if cse_lv >= 3 else " (index arrays by content)" if cse_lv >= 2 else ""
            log(f"cse: {n0} -> {len(code)} instructions{tag}")
        code = dce(code)
        if cse_lv >= 4:
            code, npull = pull_gather(code, space)
            if npull:
                code = cse(code, content=True, cfg=True)[0]
                code = dce(code)
            log(f"pull_gather: {npull} gathers pulled through ew -> {len(code)} instructions")
        self.sliced, self.ext = sliced, {}
        self.stiles = {}     # scratch register -> tile count of the vector it stands for (_scratch, tiles)
        if sliced:
            code, D = self._sliced(code, prog, mesh, P, tiles, chip_split(P, chip_cores, chip_line), log, space)
        n0 = sum(1 for i in code if i[0] == "copy")
        code, self.ren = coalesce(code, space)
        for r, t in (D.items() if sliced else ()):     # a merged register spans its widest member
            self.ext[self.ren(r)] = max(self.ext.get(self.ren(r), 0), t)
        code = dce(code)
        log(f"IR: {len(code)} instructions, copies {n0} -> {sum(1 for i in code if i[0] == 'copy')}")
        _single_tile = (tiles == 1) if tiles is not None else (mesh.nCells <= P * LANES)
        if lsched and not _single_tile:
            code = _lsched(code, space, log)
        if self.redm:
            code = _adjacent_reduces(code)
        self.code = code
        self.space = space
        self.imm = {ins[1]: self.F(ins[2]) for ins in code if ins[0] == "imm"}
        self.pre = {ins[1]: ins[2] for ins in code if ins[0] in ("const", "state")}
        # a constant copy coalescing merged with a variable (Var(zeros) of a Krylov loop) is written later: it is not
        # a constant any more, and fetching it from DRAM would read the initial value after the loop wrote the tile
        written = {d for ins in code if ins[0] not in ("const", "state") for d in _uses_defs(ins)[1]}
        self.const_regs = {ins[1] for ins in prog.code if ins[0] == "const"} - written
        self.prog_pre = {ins[1]: ins[2] for ins in prog.code if ins[0] in ("const", "state")}
        if layout in ("lattice", "grid"):
            from .lattice import lattice_coords, lattice_lanes, grid_lanes
            X = lattice_coords(mesh)
            assert X is not None, "mesh is not a lattice"
            if layout == "grid":
                nI = mesh.nInternalFaces
                own, lane, self.box, self.grid = grid_lanes(X, P, mesh.owner[:nI], mesh.neighbour)
                log("grid layout: grid %s, axes %s, box %s" % (self.grid + (self.box,)))
            else:
                own, lane, self.box = lattice_lanes(X, P, chips=chip_split(P, chip_cores, chip_line))
            self.lay = Layout(prog, own, P, lane, amg_vec=amg_vec, ptiles=ptiles)
        elif layout.startswith("rows"):   # rows<K>: K x strips cut along y, one row width on every core (lattice.row_lanes)
            from .lattice import lattice_coords, strip_owner, row_lanes
            X = lattice_coords(mesh)
            assert X is not None, "mesh is not a lattice"
            own = strip_owner(X, P, int(layout[4:] or 1))
            self.lay = Layout(prog, own, P, row_lanes(X, own, P), amg_vec=amg_vec, ptiles=ptiles)
        elif layout.startswith("rcbq") and not sliced:   # rcbq<Q>: rcb cores, quarter-interleaved lanes (quarter_lanes)
            own = rcb(mesh.C, P, faces=mesh_faces(mesh))
            self.lay = Layout(prog, own, P, quarter_lanes(own, P, int(layout[4:])), amg_vec=amg_vec, ptiles=ptiles)
        else:
            own = self._own if sliced else (self._passed_owner if self._passed_owner is not None else rcb(mesh.C, P, chips=chip_split(P, chip_cores, chip_line), faces=mesh_faces(mesh)))
            Q = int(layout[4:]) if layout.startswith("rcbq") else LANES // 4 if order == "box" else 0
            assert not hpack or (sliced and not Q), "--hpack sorts the --sliced rcb lanes"
            hkey = export_key(own, *mesh_faces(mesh)) if hpack else None   # exported cells last in their face-count class, by receiver set
            banded = None if order == "index" else (
                self.slotL,
                rcm_rank(own, mesh_faces(mesh), P) if order == "rcm" else box_rank(own, mesh, P, per_piece=(order == "boxu")),
            )
            self.lay = Layout(prog, own, P, sliced_lanes(own, face_counts(mesh), P, Q, banded, hkey) if sliced else None, amg_vec=amg_vec, ptiles=ptiles,
                              follow=order != "index")
        self.T = max(self.lay.T, tiles or 1)   # tiles: force more tiles per vector than needed (testing)
        self.Ts = {n: (self.T if t == self.lay.T else t) for n, t in self.lay.Ts.items()}   # T: the slot stride
        assert not sliced or layout == "rcb" or layout.startswith("rcbq"), "--sliced sorts rcb lanes"
        assert order == "index" or sliced and layout == "rcb", "--order orders the lanes of --layout rcb --sliced"
        if sliced:      # the prefix property every narrow register relies on (spmd: lanes come from prep --sliced)
            fc, ln = face_counts(mesh), self.lay.lane[prog.cells.name]
            for k, Lk in enumerate(self.slotL):
                assert not (fc > k).any() or ln[fc > k].max() < Lk * LANES, f"--sliced: slot {k} is not a lane prefix (prep --sliced?)"
            for name, (L_sp, _) in getattr(self, "slotL_extra", {}).items():
                from . import sa
                sc, sln = prog.pspace[name].slot_counts, self.lay.lane[name]
                ok = sa._own(self.lay.owner[name], len(sc))
                for k, Lk in enumerate(L_sp):
                    sel = ok & (sc > k)
                    assert not sel.any() or sln[sel].max() < Lk * LANES, f"--sliced: {name} slot {k} is not a lane prefix"
        self.maps = Maps(prog, self.lay, self.space)
        self.maps.group = chip_cores
        self.masks = {}
        assert not self.red2 or (chip_cores <= LANES and P // chip_cores <= LANES)
        assert self.red2 or P <= LANES, "K * P partials exceed one fold tile"
        # fixed zeroed tiles, alternating per reduction (triples under joint_red, a second set for red2's chip sums)
        self.fold = [self._tmp(SCALAR) for _ in range((3 if joint_red else 1) * (4 if self.red2 else 2))]
        for r in self.fold:
            self.pre[r] = None
        self.nred = 0
        self.fold1_acc = set()
        self._expand_extrema()
        self._lower()
        if fusepart:
            self._fuse_partials()
        if mad:
            self._mad()
        self._fetches()
        self.maps.finish(hrun, workers=self.workers)
        hw = halo_runs(self.maps.plans[0]["send"])
        log("halo send lists (cells plan): %d words in %d runs, %.1f %% of the words in runs of 16 or more%s" % (hw[0], hw[1], 100.0 * hw[2] / max(hw[0], 1), " (--hpack)" if hpack else ""))
        assert not (hsplit and len(self.maps.plans) > 1), "hsplit reads plan 0 only (vm_ncrisc N_HALO)"
        self._split_gathers()
        if self.gbatch:
            self._group_gathers()
        self._halos()
        self.scratch_cap, self.span_homes, self.hoist, self.cap_min = scratch_cap, span_homes, hoist, cap_min
        self.span = span
        self.sched = sched
        if fuse and self.T > 1:
            self._segments()
            self._scratch()
        self._allocate()
        _trial_placed = False
        if lsplit:
            k = self._split_loops(l1_vec, cold=lsplit > 1)
            log("lsplit: %d live ranges split around innermost loops" % k)
            if k:
                self._allocate()
            else:
                _trial_placed = getattr(self, "_lsplit_reusable", False)
        self.dedup = dedup
        if _trial_placed:
            self._pre_place = self._lsplit_pre_snap
            self._lsplit_pre_snap = None
            self._lsplit_reusable = False
            self.place(l1_vec, log, _skip_place=True)
        else:
            self._pre_place = self._snap()
            self.place(l1_vec, log)

    @property
    def adj(self):
        if self._adj_cache is None:
            adj = defaultdict(set)
            reg_list = self._reg_list
            for i, m in enumerate(self._adj_bits):
                if m:
                    s = adj[reg_list[i]]
                    while m:
                        lsb = m & -m
                        s.add(reg_list[lsb.bit_length() - 1])
                        m ^= lsb
            self._adj_cache = adj
        return self._adj_cache

    def _snap(self):
        return (list(self.mir), dict(self.phys), self.ntiles, self.nvec, self.nsmall,
                len(self.space), dict(self.ext), self._adj_bits, self._reg_id, self._reg_list,
                list(self.vsize0), list(self.vslots),
                dict(self.hphys), dict(self.halo_plan), list(self.hoff), self.hwords, self.hwords_plan,
                self.nhalo, set(self.live_entry), self.halo_peak, self.halo_peak_readers)

    def keep(self):
        """The whole machine as placed and encoded now, for back(): an --l1 auto search that tries one more slot and
        drops it puts this back instead of placing and encoding the kept slot count again (a minute on motorbike Small).
        Containers are copied one level deep because place() and encoding refill some of them in place."""
        return {k: (v, (v.copy() if isinstance(v, (list, dict, set)) else None)) for k, v in self.__dict__.items()}

    def back(self, kept):
        self.__dict__.clear()
        for k, (v, c) in kept.items():
            if c is not None:
                if isinstance(v, list):
                    v[:] = c
                else:
                    v.clear()
                    v.update(c)
            self.__dict__[k] = v

    def _restore(self, snap):
        (mir, phys, self.ntiles, self.nvec, self.nsmall, nsp, ext,
         self._adj_bits, self._reg_id, self._reg_list, vsize0, vslots, hphys, halo_plan, hoff,
         self.hwords, self.hwords_plan, self.nhalo, live_entry,
         self.halo_peak, self.halo_peak_readers) = snap
        self._adj_cache = None
        self.mir, self.phys = list(mir), dict(phys)
        del self.space[nsp:]
        self.ext = dict(ext)
        self.vsize0, self.vslots = list(vsize0), list(vslots)
        self.hphys, self.halo_plan, self.hoff = dict(hphys), dict(halo_plan), list(hoff)
        self.live_entry = set(live_entry)

    def place(self, l1_vec, log=lambda *a: None, _skip_place=False):
        """(Re)do the L1/DRAM placement and the syncs for l1_vec vector slots in L1 (None: all)."""
        self._place_gen = getattr(self, "_place_gen", 0) + 1
        for _attr in ("_enc_analysis_cache", "_enc_arena_once"):
            if hasattr(self, _attr):
                delattr(self, _attr)
        if not _skip_place:
            self._restore(self._pre_place)
            self._place(l1_vec)
        if self.dedup:
            self._dedup()
        if self.gsplit:
            self._gather_split()
        if self.bgather:
            self._b_gathers()
        if self.bscal:
            self._b_scalars()
        if self.narrow_on:
            self._narrow()
        self._sync()
        if self.deadpass:
            self._split_cell_masks()
        if self.kfold:
            self._kfold()
        if self.deadpass:
            self._dp_reserve()
        log(self.summary())

    def kfolds(self, u):
        """--kfold: an ldr the fold table serves: an in-place fp32 DRAM constant read plainly (no shift, no patch)."""
        return bool(getattr(self, "kfold", False) and u[0] == "ldr" and u[2] is not None and self.phys[u[2]] >= KBASE
                    and self.fetched_from.get(u[2]) not in self.narrow and u[3] == 0 and u[4] is None)

    def _kfold(self):
        """Reserve the fold table's arena tiles behind every register: 4 header words, then a 2-bit code per constant
        page. T more entries than pages: a loop may read past a constant's own tiles (codes there: the next pages')."""
        self.kfold_tile = self.ntiles
        self.kfold_tiles = -(-(4 + -(-(self.cpages + self.T) // 16)) // LANES)
        self.ntiles += self.kfold_tiles

    def _dp_reserve(self):
        """Reserve arena tile(s) at the end of the arena for the --deadpass live-tile bitmap table (Encoded may grow
        dp_tiles if a large program's palette table exceeds 1 tile)."""
        self.dp_tile = self.ntiles
        self.dp_tiles = 1
        self.ntiles += self.dp_tiles

    def _mask_full_tiles(self, sp_name):
        """Number of leading tiles [0, t_full) of space sp_name where every lane of every core (across all chips)
        belongs to a valid element (so cell_mask is identically 1.0 on all 1024 lanes)."""
        mr = self.masks.get(sp_name)
        if mr is None:
            return 0
        nt = self.Ts.get(sp_name, 1)
        if nt <= 1:
            return 0
        lo, hi = self.maps.cores or (0, self.P)
        own = self.lay.owner[sp_name]
        lane = self.lay.lane[sp_name]
        sel = (own >= lo) & (own < hi)
        v = np.asarray(self.pre[mr], self.F)
        all_one = bool(np.all(v[sel] == 1.0)) if sel.any() else True
        if not gall(all_one):
            return 0
        occ = np.bincount((own[sel] - lo) * nt + (lane[sel] // LANES), minlength=(hi - lo) * nt).reshape(hi - lo, nt)
        full = (occ == LANES).all(axis=0)
        t_full = int(np.argmin(full)) if not full.all() else nt
        return int(gmin(t_full))

    @staticmethod
    def _uop_rw(u):
        k = u[0]
        if k in ("ld", "lds", "ldr", "fill", "rvf"):
            return (), (u[1],)
        if k == "cpd":
            return (u[1],), (u[2],)
        if k == "op":
            if u[1] in ("where", "mad", "msb"):
                return (u[3], u[4], u[5]), (u[2],)
            return (u[3], u[4]), (u[2],)
        if k in ("un", "fold"):
            return (u[2] if k == "un" else u[1],), (u[2] if k == "un" else u[1],)
        return (), ()

    def _strip_mask_blk(self, blk, mask_full):
        """Remove cell_mask loads and where(mask, a, b) ops whose mask is identically 1.0 on full tiles.
        Returns (new_blk, used_mask_spaces) where used_mask_spaces is empty if nothing changed."""
        uops, stores = blk[1], blk[2]
        store_slots = {s for s, _ in stores}
        drop_idx = set()
        replace = {}
        used_spaces = set()
        for i, u in enumerate(uops):
            r = None
            if u[0] == "ld" and u[2] in mask_full:
                r = u[2]
            elif u[0] == "ldr" and u[2] in mask_full and u[3] == 0 and u[4] is None and not u[5]:
                r = u[2]
            if r is None:
                continue
            ms = u[1]
            wheres = []
            ok = True
            overwritten = False
            for k in range(i + 1, len(uops)):
                uk = uops[k]
                rd, wr = self._uop_rw(uk)
                if ms in rd:
                    if uk[0] == "op" and uk[1] == "where" and uk[3] == ms and uk[4] != ms and uk[5] != ms:
                        wheres.append(k)
                    else:
                        ok = False
                        break
                if ms in wr:
                    overwritten = True
                    break
            if ok and not overwritten and ms in store_slots:
                ok = False
            if ok and wheres:
                drop_idx.add(i)
                used_spaces.add(mask_full[r])
                for k in wheres:
                    uk = uops[k]
                    if uk[2] == uk[4]:
                        drop_idx.add(k)
                    else:
                        replace[k] = ("cpd", uk[4], uk[2])
        if not used_spaces:
            return blk, set()
        new_uops = []
        for i, u in enumerate(uops):
            if i in drop_idx:
                continue
            new_uops.append(replace.get(i, u))
        # Drop dead fill uops (e.g. fill(false_slot, 0.0)) whose slot is no longer read
        kept = []
        for i, u in enumerate(new_uops):
            if u[0] == "fill":
                fs = u[1]
                used = False
                for k in range(i + 1, len(new_uops)):
                    rd, wr = self._uop_rw(new_uops[k])
                    if fs in rd:
                        used = True
                        break
                    if fs in wr:
                        break
                else:
                    if fs in store_slots:
                        used = True
                if not used:
                    continue
            kept.append(u)
        return ("blk", kept, stores), used_spaces

    def _split_cell_masks(self):
        """Split tile loops that mask with cell_mask into two ranges: [0, t_full) with cell_mask + where(cell_mask, x, 0)
        removed, and [t_full, bt) keeping the original masked body. Bitwise-exact because tiles 0..t_full-1 have
        cell_mask == 1.0 on every lane of every core."""
        full_by_sp = {nm: self._mask_full_tiles(nm) for nm in self.masks}
        mask_full = {}
        for nm, mr in self.masks.items():
            if full_by_sp.get(nm, 0) > 0:
                mask_full[mr] = nm
        for r, src in getattr(self, "fetched_from", {}).items():
            if src in mask_full:
                mask_full[r] = mask_full[src]
        if not mask_full:
            return
        # Find outer-loop range (for deadpass_broken == 2 so we break an outer reduction if present)
        labels = {ins[1]: idx for idx, ins in enumerate(self.mir) if ins[0] == "label"}
        outer_lo, outer_hi = 0, len(self.mir) - 1
        for idx, ins in enumerate(self.mir):
            if ins[0] in ("jump", "jumpif") and ins[-1] in labels and labels[ins[-1]] < idx:
                if idx - labels[ins[-1]] > (outer_hi - outer_lo if outer_lo else -1):
                    outer_lo, outer_hi = labels[ins[-1]], idx
        out = []
        self.mask_split_n = 0
        self.mask_split_broke = None
        for j, ins in enumerate(self.mir):
            op = ins[0]
            if op not in ("blk", "seg"):
                out.append(ins)
                continue
            blks = [ins] if op == "blk" else [x for x in ins[1] if x[0] == "blk"]
            bt = self.tiles(blks)
            if bt <= 1 or bt >= 256:
                out.append(ins)
                continue
            if op == "blk":
                lean_ins, used_sp = self._strip_mask_blk(ins, mask_full)
            else:
                new_items, used_sp = [], set()
                for x in ins[1]:
                    if x[0] == "blk":
                        lx, usp = self._strip_mask_blk(x, mask_full)
                        new_items.append(lx)
                        used_sp |= usp
                    else:
                        new_items.append(x)
                lean_ins = ("seg", new_items)
            if not used_sp:
                out.append(ins)
                continue
            t_split = min(min(full_by_sp[nm] for nm in used_sp), bt)
            if t_split <= 0:
                out.append(ins)
                continue
            self.mask_split_n += 1
            if t_split >= bt:
                out.append(lean_ins)
            elif (self.deadpass_broken == 2
                  and (outer_lo <= j <= outer_hi or outer_lo == 0)):
                # Broken arm 2: drop the masked tail tile(s) [t_split, bt)
                out.append(lean_ins)
                if self.mask_split_broke is None:
                    self.mask_split_broke = f"mir {j}: dropped tail cell_mask on tiles {t_split}..{bt - 1}"
            else:
                out.append(("range", 0, t_split, lean_ins))
                out.append(("range", t_split, bt, ins))
        self.mir = out

    def _sliced(self, code, prog, mesh, P, tiles, chips, log, space=None):
        """--sliced: each core's cells (and degree-sorted coarse AMG levels) sorted widest first, so ELL slot k is a
        lane prefix of L_k tiles; every register gets the tiles it is read over (slot_extents), and a fold step over a
        slot narrower than its result becomes copy + in-place update of the first L_k tiles (the copy coalesces away
        when the accumulator dies there)."""
        if space is None:
            space = prog.space
        self._own = own = self._passed_owner if self._passed_owner is not None else rcb(mesh.C, P, chips=chips, faces=mesh_faces(mesh))
        fc = face_counts(mesh)
        T = max(-(-gmax(int(np.bincount(own, minlength=P).max())) // LANES), tiles or 1)
        self.slotL = L = [max(1, -(-gmax(int(np.bincount(own[fc > k], minlength=P).max())) // LANES))
                          for k in range(gmax(int(fc.max())))]
        extra = {}
        for name, sp in prog.pspace.items():
            sc = getattr(sp, "slot_counts", None)
            if sc is None:
                continue
            from . import sa
            sp_own = own[sp.cells]
            ok = sa._own(sp_own, len(sc))
            sp_T = max(-(-gmax(int(np.bincount(sp_own[ok], minlength=P).max())) // LANES), 1)
            if sp_T > 1:
                L_sp = [max(1, -(-gmax(int(np.bincount(sp_own[ok & (sc > k)], minlength=P).max())) // LANES))
                        for k in range(gmax(int(sc[ok].max(initial=0))))]
                extra[name] = (L_sp, sp_T)
        self.slotL_extra = extra
        D = slot_extents(code, space, prog.cells, prog.slotfold, L, T, extra=extra)
        L_map = {prog.cells.name: T, **{n: t for n, (_, t) in extra.items()}}
        out, nf = [], 0
        for ins in code:
            d = ins[1] if ins[0] == "ew" else None
            if d in prog.slotfold and len(ins) == 5:
                sp_d = space[d]
                if sp_d.name in L_map and space[ins[3]] is sp_d and D.get(ins[4], L_map[sp_d.name]) < D.get(d, 0):
                    out += [("copy", d, ins[3]), ("ew", d, ins[2], d, ins[4])]
                    nf += 1
                    continue
            out.append(ins)
        ews = [i for i in code if i[0] == "ew" and space[i[1]] is prog.cells]
        ex_str = "".join(f"; {n} slot tiles {ls} of {t}" for n, (ls, t) in extra.items())
        log(f"sliced: slot tiles {L} of T {T}{ex_str}; {nf} fold steps in place; cells ew {len(ews)}, op-tiles "
            f"{sum(min([D.get(x, T) for x in i[3:] if space[x] is prog.cells] + [D.get(i[1], 0)]) for i in ews)} vs {len(ews) * T}")
        return out, D

    def loop(self, ins):
        """Tile passes of an ew / copy: its narrowest vector (a sliced fold step runs over its slot operand only)."""
        return min(self.size(x) for x in [ins[1]] + list(ins[2:3] if ins[0] == "copy" else ins[3:]) if self.is_vec(x))

    # ---- registers
    def is_vec(self, r):
        """A vector: T tiles per core (cells, wide patches). Everything else (scalars, patch vectors) is one tile."""
        return type(r) is int and self.space[r].name in self.lay.wide

    def size(self, r):
        if type(r) is not int or self.space[r].name not in self.lay.wide:
            return 1
        ext = self.ext
        return max(1, ext[r]) if r in ext else self.Ts[self.space[r].name]

    def tiles(self, blks):
        """Tile-loop count of a block or of a fused segment's blocks: every vector it touches has the same tile count."""
        # a stacked register read by a block that writes no stacked register (bsum, L1 or DRAM loads) is read a
        # block at a time: it loops over its base's tiles. An elementwise op on stacked registers loops over all of it.
        space = self.space
        wide = self.lay.wide
        ext = self.ext
        Ts = self.Ts
        st = getattr(self, "stiles", None)
        ts = set()
        add_ts = ts.add
        for x in blks:
            has_sto = False
            for _, r in x[2]:
                if type(r) is int:
                    sp = space[r]
                    if sp.stack:
                        has_sto = True
                    if sp.name in wide:
                        add_ts(max(1, ext[r]) if r in ext else Ts[sp.name])
                if st and r in st:
                    add_ts(st[r])
            for u in x[1]:
                u0 = u[0]
                if u0 == "ld" or u0 == "lds" or u0 == "rvf" or u0 == "ldr":
                    r = u[2]
                    if r is None or r == "__anchor__":
                        continue
                    if type(r) is int:
                        sp = space[r]
                        if not has_sto and (u0 == "lds" or u0 == "ldr") and sp.stack:
                            bn = sp.stack[0].name
                            add_ts(Ts[bn] if bn in wide else 1)
                            continue
                        if sp.name in wide:
                            add_ts(max(1, ext[r]) if r in ext else Ts[sp.name])
                    if st and r in st:
                        add_ts(st[r])
        if self.sliced and ts:      # a block runs over its narrowest vector; wider ones are read at their first tiles
            return min(ts)
        assert len(ts) <= 1, f"a block mixes vectors of {sorted(ts)} tiles"
        return ts.pop() if ts else self.T

    def _tmp(self, space):
        self.space.append(space)
        return len(self.space) - 1

    def _mask(self, sp):
        if sp.name not in self.masks:
            r = self._tmp(sp)
            self.masks[sp.name] = r
            self.pre[r] = np.ones(sp.n, self.F)      # preloaded; padding lanes are 0 by the scatter
        return self.masks[sp.name]

    def _expand_extrema(self):
        """A max or min reduction becomes gathers, elementwise max / min and one sum, so the device needs no op of its
        own for it. The elements are ranked by (core, lane); in round k every rank that is a multiple of 2^(k+1) takes
        the extremum of itself and the rank 2^k above it (or of itself alone at the end of the vector), so after
        log2(n) rounds rank 0 holds the result. Lanes a round does not name are not read again. A one-hot constant
        times that vector, summed, is the scalar on every core: a sum of zeros and one value, so nothing is rounded.
        Low rounds stay inside a core; a round that crosses cores reads one halo value per pair."""
        out, consts = [], []
        for ins in self.code:
            if ins[0] != "reduce" or ins[2] == "sum":
                out.append(ins)
                continue
            _, r, kind, x = ins
            sp = self.space[x]
            assert kind in ("max", "min") and sp is not SCALAR, ins
            assert not self.is_vec(x) or self.size(x) == self.Ts[sp.name], "a reduction over a narrowed register"
            order = np.lexsort((self.lay.lane[sp.name], self.lay.owner[sp.name]))
            s = 1
            while s < sp.n:
                dst = np.arange(0, sp.n, 2 * s)
                g, y = self._tmp(sp), self._tmp(sp)
                out.append(("gather", g, [(x, order[dst], order[np.where(dst + s < sp.n, dst + s, dst)])]))
                out.append(("ew", y, kind, x, g))
                x, s = y, 2 * s
            w, y = self._tmp(sp), self._tmp(sp)
            self.pre[w] = self.prog_pre[w] = (np.arange(sp.n) == order[0]).astype(self.F)
            self.const_regs.add(w)
            consts.append(("const", w, self.pre[w]))
            out += [("ew", y, "mul", x, w), ("reduce", r, "sum", y)]
        self.code = consts + out

    # ---- IR -> MIR
    def _lower(self):
        code = self.code
        # read at a run's last instruction only: one followed by anything but ew/copy (or the last one)
        n = len(code)
        _, _reg_id, _, _lout = _ir_live_outs_bits(code, strong=False)
        mir = []
        run, run_end = [], None
        self.halo_of = {}

        def fuse(ins_list, live):
            if ins_list:
                stacks = {x[2]: self.space[x[2]].stack[1:] for x in ins_list if x[0] == "bsum"}
                mir.extend(_Fuser(list(ins_list), live, self.imm, self.nslot, stacks=stacks).finish())

        def flush():
            if not run:
                return
            if self.T == 1:
                fuse(run, _BitMaskSet(_lout[run_end], _reg_id))
            else:
                # a vector block runs once per tile, so a one-tile update inside it would run T times: those
                # instructions go first in their own blocks; a scalar write that a pending vector instruction
                # still reads (or writes) ends the group
                groups, S, V = [], [], []
                for ins in run:
                    if not self.is_vec(ins[1]):      # scalars and patch vectors: one tile, run once
                        if ins[1] in _ews_reads(V) | {x[1] for x in V} or (ins[0] == "bsum" and ins[2] in {x[1] for x in V}):
                            groups += [S, V]
                            S, V = [], []
                        S.append(ins)
                    else:
                        V.append(ins)
                groups += [S, V]
                # vectors of different tile counts (multigrid levels) never share a block: one V group per count,
                # each in program order (an ew reads only its own space and one-tile values, so they are independent)
                split = []
                for g in groups:
                    ts = list(dict.fromkeys(self.loop(x) for x in g)) if g and self.is_vec(g[0][1]) else []
                    if len(ts) > 1:
                        for x in g:
                            assert all(self.size(y) == self.size(x[1]) or self.sliced and self.size(y) >= self.loop(x)
                                       for y in _ews_reads([x]) if self.is_vec(y) and x[0] != "bsum"), x
                        if self.sliced:   # a fold step reads the ops around it: consecutive runs, in order
                            for x in g:
                                if split and split[-1] and split[-1][0] in g and self.loop(split[-1][0]) == self.loop(x):
                                    split[-1].append(x)
                                else:
                                    split.append([x])
                        else:
                            split += [[x for x in g if self.loop(x) == t] for t in ts]
                    else:
                        split.append(g)
                groups = split
                for i, g in enumerate(groups):
                    extra = _ews_reads([x for h in groups[i + 1:] for x in h])
                    fuse(g, _BitMaskSet(_lout[run_end], _reg_id, extra))
            run.clear()
        skip = set()
        for idx, ins in enumerate(code):
            if idx in skip:
                continue
            op = ins[0]
            if op in ("ew", "copy"):
                run.append(ins)
                run_end = idx
                continue
            if op == "bsum":
                if any(x[1] == ins[2] for x in run):
                    flush()
                run.append(ins)
                run_end = idx
                continue
            flush()
            if op in ("imm", "const", "state"):
                continue
            if op == "gather":
                dsp = self.space[ins[1]]
                mid = self.maps.map_of(dsp, ins[2], self.size(ins[1]) * LANES if self.is_vec(ins[1]) and self.size(ins[1]) < self.T else None)
                mir.append(("gather", ins[1], mid, [(s, None) for s, _, _ in ins[2]]))
            elif op == "bsum":
                # S tile blocks of the stacked register summed in one block: block k read by a tile-shifted load
                _, S, w = self.space[ins[2]].stack
                mir.append(("blk", [("lds", 0, ins[2], 0)] + [u for k in range(1, S) for u in
                            (("lds", 1, ins[2], k * w), ("op", "add", 0, 0, 1))], [(0, ins[1])]))
            elif op == "reduce":
                # joint_red: up to three adjacent independent sums leave in one cross-core reduction ('red2')
                group = [ins]
                while self.joint_red and len(group) < 3 and idx + len(group) < len(code):
                    nxt = code[idx + len(group)]
                    if nxt[0] != "reduce" or any(nxt[3] == g[1] for g in group):
                        break
                    group.append(nxt)
                pair = len(group) > 1
                skip.update(range(idx + 1, idx + len(group)))
                k, nj = self.nred % 2, 3 if self.joint_red else 1
                self.nred += 1
                folds = self.fold[nj * k:nj * k + nj]
                parts, tmps = [], []
                for g in group:
                    assert g[2] == "sum", g
                    x = g[3]
                    sp = self.space[x]
                    assert sp is not SCALAR
                    part = self._tmp(SCALAR)
                    partial = [("ld", 0, x), ("ld", 1, self._mask(sp)), ("fill", 2, 0.0),
                               ("op", "where", 0, 1, 0, 2), ("fold", 0)]
                    if self.is_vec(x) and self.T > 1 and self.fold1 and not self.fusepart:   # fusepart folds once itself
                        # fold1: the masked tiles add lane by lane into one tile, folded once (not once per tile)
                        acc = self._tmp(SCALAR)
                        self.fold1_acc.add(acc)
                        mir.append(("blk", [("ld", self.nslot - 1, "__anchor__"), ("fill", 0, 0.0)], [(0, acc)]))
                        mir.append(("blk", partial[:-1] + [("ld", 1, acc), ("op", "add", 0, 0, 1)], [(0, acc)]))
                        mir.append(("blk", [("ld", 0, acc), ("fold", 0)], [(0, part)]))
                        parts.append(part)
                        tmps.append(self._tmp(SCALAR))
                        continue
                    if self.is_vec(x) and self.T > 1:     # per-tile partials accumulate into part
                        mir.append(("blk", [("ld", self.nslot - 1, "__anchor__"), ("fill", 0, 0.0)], [(0, part)]))
                        partial += [("ld", 1, part), ("op", "add", 0, 0, 1)]
                    mir.append(("blk", partial, [(0, part)]))
                    parts.append(part)
                    tmps.append(self._tmp(SCALAR))
                ng = len(group)
                if self.red2:   # scope 1: this chip's partials; scope 2: the K chip sums
                    mir.append(_red(folds[:ng], parts, 1))
                    mir.append(("blk", [u for i in range(ng) for u in (("ld", i, folds[i]), ("fold", i))],
                                [(i, tmps[i]) for i in range(ng)]))
                    folds = self.fold[2 * nj + nj * k:2 * nj + nj * k + nj]
                    mir.append(_red(folds[:ng], tmps, 2))
                    tmps = [self._tmp(SCALAR) for _ in group]
                else:
                    mir.append(_red(folds[:ng], parts, 0))
                mir.append(("blk", [u for i in range(len(group)) for u in (("ld", i, folds[i]), ("fold", i))],
                            [(i, tmps[i]) for i in range(len(group))]))
                for g, tmp in zip(group, tmps):
                    if self.bcast_run:   # the broadcast opens the next fused run: its consumers share the block
                        run.append(("bcast", g[1], tmp))
                        run_end = idx + len(group) - 1
                    else:
                        mir.append(("blk", [("rvf", 0, tmp)], [(0, g[1])]))
            elif op == "out":
                r = ins[2]
                if r in self.imm:
                    t = self._tmp(SCALAR)
                    mir.append(("blk", [("ld", self.nslot - 1, "__anchor__"), ("fill", 0, self.imm[r])], [(0, t)]))
                    r = t
                mir.append(("out", ins[1], r))
            elif op == "jumpif":
                if ins[1] in self.imm:
                    if self.imm[ins[1]] != 0:
                        mir.append(("jump", ins[2]))
                    continue
                mir.append(("jumpif", ins[1], ins[2]))
            elif op in ("label", "jump"):
                mir.append(ins)
            elif op == "keep":
                mir.append(("keep", [r for r in ins[1] if r not in self.imm]))
            else:
                raise NotImplementedError(op)
        flush()
        self.mir = mir

    # ---- fusepart: a reduction's per-tile partial (mask, fold, accumulate) joins the fused block that computes the
    # summand, which then never goes to L1: per partial one load and one store fewer per tile, the mask loaded once
    # per block, and one block fewer.
    @staticmethod
    def _slots(u):
        k = u[0]
        if k in ("ld", "fill", "fold", "rvf", "lds", "ldr"):
            return [u[1]]
        if k == "op":
            return list(u[2:])
        if k == "cpd":
            return [u[1], u[2]]
        if k == "un":
            return [u[2]]
        return None

    # ---- mad: a multiply whose product is only read by the next add or subtract of the block becomes one SFPU pass
    # (C_MAD: o + x y, C_MSB: o - x y; addcmul) instead of two, the product never taking a Dest slot of its own.
    @staticmethod
    def _rw(u):
        k = u[0]
        if k in ("ld", "fill", "lds", "ldr", "rvf"):
            return (), (u[1],)
        if k in ("fold",):
            return (u[1],), (u[1],)
        if k == "op":
            return tuple(u[3:]), (u[2],)
        if k == "cpd":
            return (u[1],), (u[2],)
        if k == "un":
            return (u[2],), (u[2],)
        raise NotImplementedError(k)

    def _mad(self):
        n = 0
        for b in self.mir:
            if b[0] != "blk":
                continue
            U, stored = b[1], {s for s, _ in b[2]}
            i = 0
            while i < len(U):
                u = U[i]
                if u[0] != "op" or u[1] != "mul":
                    i += 1
                    continue
                s, x, y = u[2], u[3], u[4]
                j, fuse, sink = i + 1, None, True
                while j < len(U):
                    rd, wr = self._rw(U[j])
                    if s in rd or s in wr:
                        v = U[j]
                        if v[0] == "op" and v[1] in ("add", "sub") and v[3] != v[4] and s in v[3:5] and \
                                (v[1] == "add" or v[4] == s):
                            fuse = j
                        break
                    if x in wr or y in wr:
                        sink = False
                    j += 1
                if fuse is not None:
                    v = U[fuse]
                    o, out = (v[4] if v[3] == s else v[3]), v[2]
                    live = False
                    if out != s:
                        for w in U[fuse + 1:]:
                            rd, wr = self._rw(w)
                            if s in rd or s in wr:
                                live = s in rd
                                break
                        else:
                            live = s in stored
                    # hoist (the operands were reused before the add): the add's other operand keeps its value and
                    # its output is untouched between the multiply and the add, so the add can run at the multiply
                    if not live and not sink:
                        sink = None
                        if all(o not in self._rw(w)[1] and out not in self._rw(w)[0] + self._rw(w)[1]
                               for w in U[i + 1:fuse]):
                            sink = False
                    if not live and sink is not None:
                        mad = ("op", "mad" if v[1] == "add" else "msb", out, x, y, o)
                        if sink:
                            U[fuse] = mad
                            del U[i]
                        else:
                            U[i] = mad
                            del U[fuse]
                        n += 1
                        continue
                i += 1
        self._log("mad: %d multiply-adds fused" % n)

    def _fuse_partials(self):
        mir = self.mir

        def partial(x):
            if x[0] != "blk" or len(x[2]) != 1 or x[2][0][0] != 0:
                return None
            u = x[1]
            if len(u) < 5 or u[0][:2] != ("ld", 0) or u[1][:2] != ("ld", 1) or u[2] != ("fill", 2, 0.0) or \
                    u[3] != ("op", "where", 0, 1, 0, 2) or u[4] != ("fold", 0):
                return None
            if len(u) == 5:
                return u[0][2], u[1][2], None, x[2][0][1]
            if len(u) == 7 and u[5][:2] == ("ld", 1) and u[6] == ("op", "add", 0, 0, 1) and u[5][2] == x[2][0][1]:
                return u[0][2], u[1][2], x[2][0][1], x[2][0][1]
            return None
        uses = Counter(r for x in mir for r in _mir_uses(x) if not isinstance(r, tuple))
        merged = {}          # producer index -> (free slots, [(x slot, part, accumulate)])
        drop, moved = set(), []
        for j, x in enumerate(mir):
            p = partial(x)
            if p is None:
                continue
            xr, mask, acc, part = p
            if uses[xr] != 1:
                continue
            i = j - 1
            while i >= 0 and mir[i][0] == "blk" and not any(r == xr for _, r in mir[i][2]):
                i -= 1
            if i < 0 or mir[i][0] != "blk" or i in drop:
                continue
            prod = mir[i]
            sx = next(s for s, r in prod[2] if r == xr)
            if i not in merged:
                # the appended uops run after every uop of the block and the stores read their slots at its end:
                # every slot the block does not store is free by then
                if any(self._slots(u) is None for u in prod[1]):
                    continue
                stored = {s for s, _ in prod[2]}
                free = [s for s in range(self.nslot) if s not in stored]
                if len(free) < 2:
                    continue
                merged[i] = (free[:3] if len(free) >= 3 else [free[0], free[1], free[0]], mask, [])
            elif merged[i][1] != mask or len(set(merged[i][0])) < 3:
                continue
            # the blocks in between must not touch the accumulator (its zero init moves above the producer)
            if acc is not None:
                init = j - 1
                if not (mir[init][0] == "blk" and mir[init][2] == [(0, acc)] and
                        mir[init][1] == [("ld", self.nslot - 1, "__anchor__"), ("fill", 0, 0.0)]):
                    continue
                moved.append((i, init))
                drop.add(init)
            merged[i][2].append((sx, part, acc, xr))
            drop.add(j)
        if not merged and not self.fold1:
            return
        out = []
        for i, x in enumerate(mir):
            if i in drop:
                continue
            for k, init in moved:
                if k == i:
                    out.append(mir[init])
            if i in merged:
                (m, z, tq), mask, parts = merged[i]
                uops = list(x[1]) + [("ld", m, mask), ("fill", z, 0.0)]
                once = self.fold1 and all(acc is not None for _, _, acc, _ in parts)
                for sx, part, acc, _ in parts:
                    # fold1: the masked tiles add lane by lane into part, folded once after the block
                    uops += [("op", "where", sx, m, sx, z)] + ([] if once else [("fold", sx)])
                    if acc is not None:
                        uops += [("ld", tq, acc), ("op", "add", sx, sx, tq)]
                xr = {r for _, _, _, r in parts}
                x = ("blk", uops, [(s, r) for s, r in x[2] if r not in xr] + [(sx, part) for sx, part, _, _ in parts])
                if once:
                    for _, part, _, _ in parts:
                        self.fold1_acc.add(part)
                    out.append(x)
                    x = ("blk", [u for k, (_, part, _, _) in enumerate(parts) for u in (("ld", k, part), ("fold", k))],
                         [(k, part) for k, (_, part, _, _) in enumerate(parts)])
            elif self.fold1:
                p = partial(x)
                if p is not None and p[2] is not None:
                    xr, mask, acc, part = p
                    self.fold1_acc.add(part)
                    out.append(("blk", list(x[1][:4]) + list(x[1][5:]), x[2]))
                    x = ("blk", [("ld", 0, part), ("fold", 0)], [(0, part)])
            out.append(x)
        if merged:
            self._log("fusepart: %d partials into %d blocks" % (sum(len(v[2]) for v in merged.values()), len(merged)))
        self.mir = out

    # ---- constants live in DRAM; B fetches one into a tile before its first use in a straight-line segment.
    # Constants read inside an inner (Krylov) loop stay resident.
    def _fetches(self, ahead=6):
        mir = self.mir
        labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
        depth = np.zeros(len(mir), np.int64)
        for j, ins in enumerate(mir):
            if ins[0] in ("jump", "jumpif"):
                t = labels[ins[-1]]
                if t < j:
                    depth[t:j + 1] += 1
        consts = {r for r, v in self.pre.items() if v is not None and r not in self.masks.values()
                  and r in self.const_regs}
        resident = set()
        for j, ins in enumerate(mir):
            if depth[j] >= 2:
                resident |= set(_mir_uses(ins)) & consts
        if self.T == 1:
            # Small 1-tile/core cases (e.g. pitzDaily) have abundant spare L1; keep depth>=1 constants resident to eliminate B_FETCH.
            d1_cnt = {}
            for j, ins in enumerate(mir):
                if depth[j] >= 1:
                    for r in _mir_uses(ins):
                        if r in consts and r not in resident:
                            d1_cnt[r] = d1_cnt.get(r, 0) + 1
            budget = max(0, 120 - sum(self.size(r) for r in resident))
            for r, _ in sorted(d1_cnt.items(), key=lambda kv: -kv[1]):
                sz = self.size(r)
                if sz <= budget:
                    resident.add(r)
                    budget -= sz
        stream = consts - resident
        out, fetched, seg_start = [], {}, 0
        self.fetched_from = {}
        for ins in mir:
            op = ins[0]
            if op in ("label", "jump", "jumpif"):
                fetched.clear()
                out.append(ins)
                seg_start = len(out)
                continue
            need = [r for r in dict.fromkeys(_mir_uses(ins)) if r in stream and r not in fetched]
            for r in need:
                t = self._tmp(self.space[r])
                self.fetched_from[t] = r
                fetched[r] = t
                out.insert(max(seg_start, len(out) - ahead), ("fetch", t, r))
            if fetched:
                ins = _rename_uses(ins, fetched)
            out.append(ins)
        self.mir = out
        self.streamed = sorted(stream)
        self.resident_consts = sorted(resident)
        # DRAM constant pages: per core, every constant's own tile count back to back (page core * cpages + coff + t)
        self.coff, self.cpages = {}, 0
        for r in self.streamed:
            self.coff[r], self.cpages = self.cpages, self.cpages + self.size(r)
        self.cpages = _dram_stride(self.cpages)

    # ---- a gather whose entries are mostly one lane offset (lattice layout) or zeros becomes a compute block (offset
    # load or zero fill) plus an NCRISC patch of the rest; a scalar NCRISC copy costs ~32 cycles a value, the block
    # ~730 cycles a tile, so the split pays from ~24 covered values per core.
    def _split_gathers(self, min_per_core=24):
        cells = self.prog.cells.name
        self.base = {}
        thresh = min_per_core * self.P

        from .. import _native

        def _one(mid):
            t = self.maps.tab[mid]
            dsp, parts = self.maps.maps[mid]
            best, ncov, nloc_m = None, len(t["zc"]), 0
            if dsp.name == cells:
                pic = [ssp.name == cells for ssp, _, _ in parts]
                if any(pic):
                    nat = _native.split_gather_mode(t, pic, ncov)
                    if nat is not None:
                        best, ncov, nloc_m = nat
                    else:
                        loc = t["kind"] == 0
                        for k, is_c in enumerate(pic):
                            if not is_c:
                                continue
                            sel = loc & (t["part"] == k) if len(parts) > 1 else loc
                            nloc_m += int(sel.sum())
                            if not sel.any():
                                continue
                            d = t["idx"][sel] - t["lane"][sel]
                            vals, cnt = np.unique(d[(d & 3) == 0], return_counts=True)
                            if len(cnt):
                                j = int(np.argmax(cnt))
                                if int(cnt[j]) > ncov:
                                    best, ncov = (k, int(vals[j])), int(cnt[j])
            if ncov < thresh:
                return mid, None, None, nloc_m, 0
            # gsmin: the 24 values a core date from a 32-cycle scalar copy. With dense tables and three gather threads
            # a patched value is ~9 cycles of wall, and the split costs a block over every tile of the destination
            # plus a C -> N handshake: a shift (or zero fill) that covers under this share of the map's values is
            # left to the gather, which then writes every lane itself. Same values in the same lanes
            if self.gsmin and ncov < self.gsmin * (len(t["core"]) + len(t["zc"])):
                return mid, None, None, nloc_m, 0
            cover = None if best is None else ((t["kind"] == 0) & (t["part"] == best[0]) & ((t["idx"] - t["lane"]) == best[1]))
            return mid, best, Maps.drop(t, cover), nloc_m, ncov if best is not None else 0

        nm = len(self.maps.tab)
        if nm > 1:
            with ThreadPoolExecutor(min(max(8, self.workers), nm)) as ex:
                res = list(ex.map(_one, range(nm)))
        else:
            res = [_one(mid) for mid in range(nm)]
        nloc = nshift = 0
        for mid, best, new_t, nloc_m, ncov_m in res:
            nloc += nloc_m
            if new_t is not None:
                self.base[mid] = best             # None: zero fill
                self.maps.tab[mid] = new_t
                nshift += ncov_m
        self._log("gather split: %d of %d local cell entries of %d maps are at their map's lane shift (%.1f %%), loaded and not gathered; shifts %s" % (
            nshift, nloc, len(self.maps.tab), 100 * nshift / max(nloc, 1), sorted({b[1] for b in self.base.values() if b is not None})))
        out = []
        for ins in self.mir:
            if ins[0] == "gather" and ins[2] in self.base:
                b = self.base[ins[2]]
                # a fill-only block needs the anchor load: it orders PACK after UNPACK's waits
                u = [("ld", self.nslot - 1, "__anchor__"), ("fill", 0, 0.0)] if b is None else \
                    [("lds", 0, ins[3][b[0]][0], b[1])]
                out.append(("blk", u, [(0, ins[1])]))
                if len(self.maps.tab[ins[2]]["core"]) + len(self.maps.tab[ins[2]]["zc"]):
                    out.append(ins)
                continue
            out.append(ins)
        self.mir = out

    def _group_gathers(self):
        """gbatch: inside each straight-line outer-body piece (before _halos), pull subsequent single-source
        gathers of the same vector source next to the first gather of that source under RAW/WAR/WAW. Cuts peak
        live halos (freeing CB_HALO L1 for --l1) and L1 span refills without changing any computed value."""
        from .census import region_of
        reg = region_of(self.mir)
        out, cur, moved = [], [], 0

        def flush():
            nonlocal moved
            if len(cur) > 2:
                piece, dm = self._group_gathers_piece(cur)
                out.extend(piece)
                moved += dm
            else:
                out.extend(cur)
            cur.clear()

        for j, ins in enumerate(self.mir):
            if reg[j] in ("outer", "top") and ins[0] not in ("label", "jump", "jumpif"):
                cur.append(ins)
            else:
                flush()
                out.append(ins)
        flush()
        self.mir = out
        self._log(f"gbatch: {moved} outer gathers grouped by source")

    def _group_gathers_piece(self, piece):
        units, i = [], 0
        while i < len(piece):
            ins, nxt = piece[i], piece[i + 1] if i + 1 < len(piece) else None
            pair = (ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and nxt[2] in self.base
                    and any(x == nxt[1] for _, x in ins[2]))
            units.append([ins, nxt] if pair else [ins])
            i += 2 if pair else 1

        def ginfo(u):
            g = u[-1]
            if g[0] != "gather":
                return None
            srcs = {x for x, _ in g[3]}
            if len(u) == 2:
                b = u[0]
                if len(b[2]) != 1 or b[2][0][1] != g[1]:
                    return None
                v = b[1][-1]
                if v[0] == "lds":
                    srcs.add(v[2])
                elif v[0] != "fill":
                    return None
            if len(srcs) != 1:
                return None
            s = next(iter(srcs))
            if not self.is_vec(s) or s == g[1] or s in self.fetched_from:
                return None
            return s, g[1]

        info = [ginfo(u) for u in units]
        ud = [({r for x in u for r in _mir_uses(x)} - {"__anchor__"},
               {r for x in u for r in _mir_defs(x)}) for u in units]
        for k, u in enumerate(units):
            if len(u) == 2:
                ud[k] = (ud[k][0] - ud[k][1], ud[k][1])

        done, res, moved = [False] * len(units), [], 0
        for k in range(len(units)):
            if done[k]:
                continue
            done[k] = True
            res.append(units[k])
            if info[k] is None:
                continue
            s = info[k][0]
            touched = set()
            for j in range(k + 1, len(units)):
                if done[j]:
                    continue
                uj, dj = ud[j]
                if s in dj:
                    break
                if info[j] is not None and info[j][0] == s:
                    dst = info[j][1]
                    if dst not in touched and s not in dj:
                        done[j] = True
                        res.append(units[j])
                        touched |= dj
                        moved += 1
                        continue
                touched |= uj | dj
        return [x for u in res for x in u], moved

    # ---- halos: one push per (straight-line segment, source value), hoisted to just after the source's last write
    def _segments(self):
        """Segment tile-loop fusion, step 1: wrap each maximal run of vector blocks that can run tile by tile as
        ('seg', blocks). A run ends at a non-block instruction it cannot move past, at a shifted read of a value the run
        defined, and at a definition of a value the run read shifted. A one-tile block independent of the run moves
        before it (the reduction's partial-sum reset), as does a fetch whose tile the run has not touched.
        With self.hoist, a gather / halo / red also stops ending runs: one independent of the run (reads nothing the
        run defines, writes nothing it touched) moves before it; one that only reads what the run defines (a halo push
        or reduction of a run value, a gather of one) moves after it, and the run continues until a block touches what
        such a deferred instruction reads or writes. Order among moved instructions is kept, so values are unchanged."""
        reads = lambda b: {u[2] for u in b[1] if u[0] in ("ld", "lds", "rvf") and u[2] != "__anchor__"} | \
            {r for u in b[1] if u[0] == "ldr" for r in (([u[2]] if u[2] is not None and u[2] != "__anchor__" else [])
                                                        + [x for x, _ in u[5] if x != "__anchor__"]
                                                        + [("H", h) for _, h in u[5] if h is not None])}
        nonlocal_r = lambda b: {u[2] for u in b[1] if u[0] == "lds" and u[2] != "__anchor__"} | \
            {r for u in b[1] if u[0] == "ldr" for r in (([u[2]] if u[2] is not None and u[2] != "__anchor__" else [])
                                                        + [x for x, _ in u[5] if x != "__anchor__"])}
        self.cuts = Counter()       # why runs ended (census only)
        one_src = self.gbatch and self.pseg >= 3 and self.span > 0
        npasses = 5 if self.tdefer else 1
        for pno in range(npasses):
            out, pre, cur, post = [], [], [], []
            defs, rd, shifted = set(), set(), set()
            pdefs, puses = set(), set()      # what the deferred instructions write / read
            gsrc_cur = None
            cur_nt = 0
            moved = 0

            def close():
                out.extend(pre)
                out.extend([("seg", list(cur))] if len(cur) > 1 else cur)
                out.extend(post)
                for x in (pre, cur, post, defs, rd, shifted, pdefs, puses):
                    x.clear()
                nonlocal npatch, gsrc_cur, psrc, cur_nt
                npatch = 0
                gsrc_cur = None
                psrc = None
                cur_nt = 0
            mir, skip, npatch, psrc = self.mir, False, 0, None
            labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
            depth = np.zeros(len(mir) + 1, int)     # pseg 2, 3: only in the outer iteration's body, not in a solve's loop
            for j, ins in enumerate(mir):
                if ins[0] in ("jump", "jumpif") and labels.get(ins[-1], j) < j:
                    depth[labels[ins[-1]]:j + 1] += 1
            do_defer = self.tdefer and pno < npasses - 1
            for i, ins in enumerate(mir):
                if skip:
                    skip = False
                    continue
                nxt = mir[i + 1] if i + 1 < len(mir) else None
                split = ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and nxt[2] in self.base and \
                    any(x == nxt[1] for _, x in ins[2])      # the first half of a split gather stays with its patch
                if split and self.pseg and self.is_vec(nxt[1]) and not (self.pseg in (2, 3) and depth[i] > 1) and not (self.pseg == 5 and depth[i] <= 1):
                    # pseg: the pair joins the run as one page the reader builds (shifted source or zeros, residue patched
                    # in), when nothing it reads is written by the run; the reader keeps one patch per stream
                    u, dst = ins[1][-1], nxt[1]
                    src = u[2] if u[0] == "lds" else None
                    srcs = {x for x, _ in nxt[3]} | ({src} if src is not None else set())
                    gsrc = next(iter(srcs)) if len(srcs) == 1 else None
                    page = ("blk", [("ldr", 0, src, u[3] if src is not None else 0, nxt[2], nxt[3])], [(0, dst)])
                    pnt = self.tiles([page])
                    if do_defer and cur and pnt < cur_nt and depth[i] <= 1 and (not one_src or gsrc is None or gsrc_cur is None or gsrc == gsrc_cur):
                        ru = srcs | {("H", h) for _, h in nxt[3] if h is not None}
                        post.extend([ins, nxt])
                        pdefs.add(dst)
                        puses |= ru
                        skip = True
                        moved += 1
                        self.cuts["tdefer-split"] += 1
                        continue
                    if one_src and (depth[i] <= 1 or not _multi()) and cur and gsrc_cur is not None and gsrc is not None and gsrc != gsrc_cur:
                        self.cuts["span-src"] += 1
                        close()
                    if (not npatch or self.pseg >= 3) and not srcs & (defs | pdefs) and dst not in defs | rd | shifted | pdefs | puses:
                        ps = src if (src is not None and src not in self.const_regs and all(x == src for x, _ in nxt[3])) else None
                        if cur and pnt != cur_nt:     # one tile count per segment, as below
                            self.cuts["tiles"] += 1
                            close()
                        elif not one_src and (depth[i] <= 1 or not _multi()) and cur and self.span >= 2 and ps is not None and psrc is not None and ps != psrc:
                            self.cuts["span-src"] += 1
                            close()
                        cur.append(page)
                        cur_nt = pnt
                        if (depth[i] <= 1 or not _multi()) and ps is not None:
                            psrc = ps
                        defs.add(dst)
                        rd |= srcs | {("H", h) for _, h in nxt[3] if h is not None}
                        shifted |= srcs
                        if one_src and (depth[i] <= 1 or not _multi()) and gsrc is not None:
                            gsrc_cur = gsrc
                        npatch, skip = 1, True
                        self.cuts["pseg"] += 1
                        continue
                if ins[0] == "blk" and not split:
                    r, d = reads(ins), {x for _, x in ins[2]}
                    if any(self.is_vec(x) for x in r | d):
                        pnt = self.tiles([ins])
                        ldr_u = [u for u in ins[1] if u[0] == "ldr"]
                        if ldr_u:
                            lsrcs = {x for u in ldr_u for x in (([u[2]] if u[2] is not None else []) + [y for y, _ in u[5]])}
                            gsrc = next(iter(lsrcs)) if len(lsrcs) == 1 else None
                            ps = ldr_u[0][2] if (len(ldr_u) == 1 and ldr_u[0][2] is not None and ldr_u[0][2] not in self.const_regs
                                                 and all(x == ldr_u[0][2] for x, _ in ldr_u[0][5])) else None
                        else:
                            gsrc, ps = None, None
                        if do_defer and cur and pnt < cur_nt and depth[i] <= 1 and (not one_src or gsrc is None or gsrc_cur is None or gsrc == gsrc_cur):
                            post.append(ins)
                            pdefs |= d
                            puses |= r
                            moved += 1
                            self.cuts["tdefer-blk"] += 1
                            continue
                        if one_src and cur and gsrc_cur is not None and gsrc is not None and gsrc != gsrc_cur:
                            self.cuts["span-src"] += 1
                            close()
                        elif not one_src and cur and self.span >= 2 and ps is not None and psrc is not None and ps != psrc:
                            self.cuts["span-src"] += 1
                            close()
                        if cur and pnt != cur_nt:     # one tile count per segment
                            self.cuts["tiles"] += 1
                            close()
                        nl = nonlocal_r(ins)
                        if nl & defs or d & shifted:
                            self.cuts["shift-dep" if cur else "none"] += 1
                            close()
                        elif r & pdefs or d & (pdefs | puses):
                            self.cuts["deferred-dep"] += 1
                            close()
                        cur.append(ins)
                        cur_nt = pnt
                        if ps is not None:
                            psrc = ps
                        defs |= d
                        rd |= r
                        shifted |= nl
                        if one_src and gsrc is not None:
                            gsrc_cur = gsrc
                        continue
                    if cur and not (r & (defs | pdefs)) and not (d & (defs | rd | pdefs | puses)):
                        pre.append(ins)
                        continue
                elif ins[0] == "fetch" and cur and ins[1] not in defs | rd | pdefs | puses:
                    pre.append(ins)
                    continue
                elif self.hoist and cur and ins[0] in ("gather", "halo", "red", "red2"):
                    u, d = set(_mir_uses(ins)), set(_mir_defs(ins))
                    if not d & (defs | rd | pdefs | puses):
                        if not u & (defs | pdefs):
                            pre.append(ins)
                            self.cuts["hoisted-" + ins[0]] += 1
                        else:
                            post.append(ins)
                            pdefs |= d
                            puses |= u
                            self.cuts["deferred-" + ins[0]] += 1
                        continue
                if cur:
                    k = "split-gather" if split else "blk-dep" if ins[0] == "blk" else ins[0]
                    if ins[0] == "gather":
                        src = {x for x, _ in ins[3]}
                        k += "-dep" if src & defs or ins[1] in defs | rd else "-indep"
                    self.cuts[k] += 1
                close()
                out.append(ins)
            close()
            self.mir = out
            if not moved:
                break

    def _schedule(self, blks):
        """Reorder a run's blocks (dependences kept: read/write, write/read, write/write on every register) so values
        die early: at each step the ready block that frees the most of the run's values net of the ones it creates,
        ties in program order. Every block computes what it did, so results are unchanged; fewer values live at once
        means fewer cap cuts, and each cut stores and re-reads the values crossing it."""
        n = len(blks)
        if n < 3:
            return blks
        U, D, pred = _block_deps(blks)
        succ = [[] for _ in range(n)]
        for j in range(n):
            for i in pred[j]:
                succ[i].append(j)
        npred = [len(p) for p in pred]
        left = Counter(r for j in range(n) for r in U[j])     # unscheduled in-run reads per register
        born = {r for j in range(n) for r in D[j] if self.is_vec(r)}
        ready, out = [j for j in range(n) if npred[j] == 0], []
        while ready:
            def score(j):
                frees = sum(1 for r in U[j] if r in born and left[r] == sum(1 for x in [j] if r in U[x]))
                return (sum(1 for r in D[j] if r in born) - frees, j)
            j = min(ready, key=score)
            ready.remove(j)
            out.append(blks[j])
            for r in U[j]:
                left[r] -= 1
            for k in succ[j]:
                npred[k] -= 1
                if npred[k] == 0:
                    ready.append(k)
        assert len(out) == n
        return out

    def _cap_runs(self):
        """Cut a run where more than scratch_cap scratch values would be live across a block boundary (each one is a
        tile of L1 on every core, whatever T is): a value the run defines and reads again further on is a scratch
        value until that read. The values crossing a cut are stored to their homes and the next piece reads them.
        Also cap each segment against the non-scratch one-tile peak so a segment under a wide patch live-set never
        inflates nsmall and shrinks DRAM gcache/ring."""
        cap, out = self.scratch_cap, []
        if cap is None:
            return
        mir = self.mir
        if self.T > 32:
            is_one = lambda r: not isinstance(r, tuple) and not self.is_vec(r)
            succ = _mir_succ(mir)
            ud = [({r for r in _mir_uses(ins) if is_one(r)}, {r for r in _mir_defs(ins) if is_one(r)}) for ins in mir]
            live_in = [set() for _ in mir]
            changed = True
            while changed:
                changed = False
                for i in range(len(mir) - 1, -1, -1):
                    o = set().union(*[live_in[j] for j in succ[i]]) if succ[i] else set()
                    inn = (o - ud[i][1]) | ud[i][0]
                    if inn != live_in[i]:
                        live_in[i], changed = inn, True
            live_out = [set().union(*[live_in[j] for j in succ[i]]) if succ[i] else set() for i in range(len(mir))]
            base_peak = max((max(len(live_in[i]), len(live_out[i])) for i in range(len(mir))), default=0)
        else:
            live_in = live_out = None
            base_peak = 0
        for i, ins in enumerate(mir):
            if ins[0] != "seg":
                out.append(ins)
                continue
            if base_peak > 0:
                live_across = len(live_in[i] | live_out[i])
                cap_i = min(cap, max(4, base_peak - live_across))
            else:
                cap_i = cap
            if not self.sched:
                pieces = self._cut(ins[1], cap_i)
            elif self.sched == 1 or len(ins[1]) < 3:
                pieces = self._cut(self._schedule(ins[1]), cap_i)
            elif self.sched == 3:
                # sched 3: sched 2's three orders, each cut where the fewest values cross (min-store cut points under
                # the same cap rule, not the first boundary over it), the order whose cuts store the fewest
                pieces = min((self._cut_dp(o, cap_i) for o in (self._schedule(ins[1]), _dfs_order(ins[1]),
                                                               _dfs_order(ins[1], rev=True))),
                             key=lambda q: (self._crossing(q), len(q)))
            else:
                # sched 2: of the greedy order and the two depth-first orders, the one whose cuts store the fewest
                # values (each crossing value is a vector store plus a re-read per later piece that reads it)
                pieces = min((self._cut(o, cap_i) for o in (self._schedule(ins[1]), _dfs_order(ins[1]),
                                                            _dfs_order(ins[1], rev=True))),
                             key=lambda q: (self._crossing(q), len(q)))
            self.cuts["cap"] += len(pieces) - 1
            out += [("seg", q) if len(q) > 1 else q[0] for q in pieces]
        self.mir = out

    def _cut(self, blks, cap):
        """Split an ordered run into pieces where more than cap scratch values would be live across a boundary."""
        last = {}
        for j, b in enumerate(blks):
            for r in _mir_uses(b):
                last[r] = j
        pieces, start, born = [], 0, {}
        live = lambda k: sum(1 for r, d in born.items() if d < k and last.get(r, -1) >= k)
        j = 0
        while j < len(blks):
            if live(j) > cap:
                # cap_min: cut where the fewest of this piece's values cross (each is stored and re-read as a
                # whole vector), not at the first boundary over the cap (where cap of them cross)
                k = j if not self.cap_min else min(range(start + 1, j + 1), key=lambda k: (live(k), -k))
                pieces.append(blks[start:k])
                start, born, j = k, {}, k
            for _, r in blks[j][2]:
                if self.is_vec(r):
                    born[r] = j
            j += 1
        pieces.append(blks[start:])
        return pieces

    def _cut_dp(self, blks, cap):
        """Split an ordered run into pieces, each with at most cap scratch values live across any of its block
        boundaries (the rule _cut applies), at the cut points that minimise the values crossing a cut: dynamic
        programme over piece starts; a value born in a piece and read at or after the piece end is stored."""
        n = len(blks)
        last = {}
        for j, b in enumerate(blks):
            for r in _mir_uses(b):
                last[r] = j
        births = [[r for _, r in b[2] if self.is_vec(r)] for b in blks]
        INF = float("inf")
        best, arg = [0] + [INF] * n, [0] * (n + 1)
        for a in range(n):
            if best[a] == INF:
                continue
            bylast, live = Counter(), 0
            for k in range(a + 1, n + 1):
                for r in births[k - 1]:
                    if last.get(r, -1) >= k:
                        bylast[last[r]] += 1
                        live += 1
                c = best[a] + live
                if c < best[k]:
                    best[k], arg[k] = c, a
                if k < n and live > cap:
                    break
                live -= bylast.pop(k, 0)
        cuts, k = [], n
        while k > 0:
            cuts.append(k)
            k = arg[k]
        bounds = [0] + cuts[::-1]
        return [blks[a:b] for a, b in zip(bounds, bounds[1:])]

    def _crossing(self, pieces):
        """Vector values a piece defines and a later piece of the same run reads (each one is stored, then re-read)."""
        n, later = 0, set()
        for q in reversed(pieces):
            defs = {r for b in q for _, r in b[2] if self.is_vec(r)}
            n += len(defs & later)
            later |= {r for b in q for r in _mir_uses(b)}
        return n

    def _scratch(self):
        """Segment tile-loop fusion, step 2: a vector a run defines and nobody reads after it lives in a one-tile
        scratch register (one tile per pass instead of T tiles in L1 or DRAM). A vector the run defines that is read
        after it AND later in the run is stored twice, to its home and to a scratch shadow the run reads (so no read
        in a run goes through a home the run wrote)."""
        self._cap_runs()
        mir = self.mir
        _, _, reg_id, _, lout_b = _liveness_bits(mir)
        for i, ins in enumerate(mir):
            if ins[0] != "seg":
                continue
            after_b = lout_b[i]
            blks, ren = ins[1], {}
            n_blks = len(blks)
            # Suffix union of uses and defs in O(k) instead of O(k^2)
            later_u = [set() for _ in range(n_blks + 1)]
            later_d = [set() for _ in range(n_blks + 1)]
            for j in range(n_blks - 1, -1, -1):
                later_u[j] = later_u[j + 1] | set(_mir_uses(blks[j]))
                later_d[j] = later_d[j + 1] | {r for _, r in blks[j][2]}
            out = []
            for j, b in enumerate(blks):
                uops = [(u[0], u[1], ren.get(u[2], u[2])) + u[3:] if u[0] in ("ld", "rvf") else u for u in b[1]]
                later = later_u[j + 1]
                later_defs = later_d[j + 1]
                sts = []
                for slot, r in b[2]:
                    ren.pop(r, None)
                    if not self.is_vec(r):
                        sts.append((slot, r))
                    elif not (after_b & (1 << reg_id[r])) or r in later_defs:
                        ren[r] = self._tmp(SCRATCH)
                        self.stiles[ren[r]] = self.size(r)
                        sts.append((slot, ren[r]))
                    elif r in later:
                        ren[r] = self._tmp(SCRATCH)
                        self.stiles[ren[r]] = self.size(r)
                        sts += [(slot, r), (slot, ren[r])]
                    else:
                        sts.append((slot, r))
                out.append(("blk", uops, sts))
            out = self._seg_fuse(out)
            mir[i] = ("seg", out) if len(out) > 1 else out[0]

    def _seg_fuse(self, blks):
        """Within one fused segment, eliminate one-tile scratch round-trips (bit-exact, same ldr order and tile count):
        1) inline a single-use pseg ldr block into its immediate consumer block;
        2) merge consecutive single-use scratch producer->consumer blocks when Dest slots fit in self.nslot."""
        def u_slots(u):
            k = u[0]
            if k in ("ld", "ldr", "lds", "fill", "rvf", "fold"):
                return (u[1],)
            if k == "cpd":
                return (u[1], u[2])
            if k == "un":
                return (u[2],)
            if k == "op":
                return u[2:]
            raise ValueError(u)

        def u_remap(u, mp):
            k = u[0]
            if k in ("ld", "ldr", "lds", "fill", "rvf", "fold"):
                return (k, mp[u[1]]) + u[2:]
            if k == "cpd":
                return (k, mp[u[1]], mp[u[2]])
            if k == "un":
                return (k, u[1], mp[u[2]])
            if k == "op":
                return (k, u[1]) + tuple(mp[x] for x in u[2:])
            raise ValueError(u)

        t_orig = self.tiles(blks)
        # Pass 1: inline single-use pseg ldr blocks ("blk", [("ldr", 0, ...)], [(0, s)]) into blks[j + 1]
        out, j = [], 0
        while j < len(blks):
            if j + 1 < len(blks):
                u0, s0 = blks[j][1], blks[j][2]
                if len(u0) == 1 and u0[0][0] == "ldr" and len(s0) == 1 and s0[0][0] == u0[0][1]:
                    s = s0[0][1]
                    if isinstance(s, int) and self.space[s] is SCRATCH and all(s not in _mir_uses(b) for b in blks[j + 2:]):
                        u1, s1 = blks[j + 1][1], blks[j + 1][2]
                        idxs = [k for k, u in enumerate(u1) if u[0] == "ld" and u[2] == s]
                        other = any((u[0] in ("lds", "rvf") and u[2] == s) or
                                    (u[0] == "ldr" and (u[2] == s or any(x == s for x, _ in u[5]))) for u in u1)
                        if len(idxs) == 1 and not other and s not in _mir_defs(blks[j + 1]):
                            k = idxs[0]
                            sl = u1[k][1]
                            ldr_u = ("ldr", sl) + u0[0][2:]
                            pre_sl = {x for u in u1[:k] for x in u_slots(u)}
                            new_u = ([ldr_u] + u1[:k] + u1[k + 1:]) if sl not in pre_sl else (u1[:k] + [ldr_u] + u1[k + 1:])
                            cand = ("blk", new_u, s1)
                            if self.tiles(out + [cand] + blks[j + 2:]) == t_orig:
                                out.append(cand)
                                j += 2
                                continue
            out.append(blks[j])
            j += 1
        blks = out

        # Pass 2: merge consecutive single-use scratch producer->consumer blocks within self.nslot Dest slots
        out, j = [], 0
        while j < len(blks):
            cur = blks[j]
            while j + 1 < len(blks):
                uA, sA = cur[1], cur[2]
                if len(sA) != 1:
                    break
                slA, rA = sA[0]
                if not (isinstance(rA, int) and self.space[rA] is SCRATCH):
                    break
                if any(rA in _mir_uses(b) for b in blks[j + 2:]):
                    break
                uB, sB = blks[j + 1][1], blks[j + 1][2]
                idxs = [k for k, u in enumerate(uB) if u[0] == "ld" and u[2] == rA]
                other = any((u[0] in ("lds", "rvf") and u[2] == rA) or
                            (u[0] == "ldr" and (u[2] == rA or any(x == rA for x, _ in u[5]))) for u in uB)
                if len(idxs) != 1 or other or rA in _mir_defs(blks[j + 1]):
                    break
                k = idxs[0]
                slB = uB[k][1]
                pre_sl = {x for u in uB[:k] for x in u_slots(u)}
                s_hold = next((s for s in (slB, slA, *range(self.nslot)) if s not in pre_sl), None)
                if s_hold is None:
                    break
                mpA = list(range(self.nslot))
                mpA[slA], mpA[s_hold] = s_hold, slA
                mpB = list(range(self.nslot))
                mpB[slB], mpB[s_hold] = s_hold, slB
                new_u = ([u_remap(u, mpA) for u in uA]
                         + list(uB[:k])
                         + [u_remap(u, mpB) for u in uB[k + 1:]])
                new_s = [(mpB[sl], r) for sl, r in sB]
                cand = ("blk", new_u, new_s)
                if self.tiles(out + [cand] + blks[j + 2:]) != t_orig:
                    break
                cur = cand
                j += 1
            out.append(cur)
            j += 1
        return out

    def _halos(self):
        mir = self.mir
        out = []
        seg = []           # current straight-line segment (index into out)
        pushed = {}        # x -> halo register, valid in this segment while x is not rewritten
        last_def = {}      # x -> position in `out` after which x was last written in this segment
        lastrd = {}        # x -> position in `out` of the last gather that read x's halo (hre)
        seg_start = 0
        self.halo_regs = []
        for ins in mir:
            op = ins[0]
            if op in ("label", "jump", "jumpif"):
                pushed.clear()
                last_def.clear()
                out.append(ins)
                seg_start = len(out)
                continue
            if op == "gather":
                need = self.maps.needs_halo(ins[2])
                parts = []
                for k, (s, _) in enumerate(ins[3]):
                    h = None
                    if k in need:
                        if self.hre and s in pushed and len(out) - lastrd[s] > self.hre:
                            del pushed[s]     # the source is unchanged: sending it again frees the slot in between
                        if s not in pushed:
                            h = len(self.halo_regs)
                            self.halo_regs.append(s)
                            pos = len(out) if self.hlate else last_def.get(s, seg_start)
                            if self.hlate and out and out[-1][0] == "blk" and any(x == ins[1] for _, x in out[-1][2]):
                                # the first half of a split gather: the pair must stay adjacent (_place builds one page
                                # from it; apart, the gather patches its residue onto a zero page and drops the local half)
                                assert s not in _mir_defs(out[-1])
                                pos -= 1
                            if self.hlate and _multi():
                                # Keep multi-component same-map gathers adjacent (e.g. off_matvec_multi band 0) by
                                # hoisting their halos together ahead of the first gather in the same-map run.
                                floor = last_def.get(s, seg_start)
                                while pos > floor:
                                    if pos >= floor + 2 and out[pos - 1][0] == "gather" and out[pos - 1][2] == ins[2] and \
                                            out[pos - 2][0] == "blk" and any(x == out[pos - 1][1] for _, x in out[pos - 2][2]) and \
                                            s not in _mir_defs(out[pos - 1]) and s not in _mir_defs(out[pos - 2]):
                                        pos -= 2
                                    elif out[pos - 1][0] == "gather" and out[pos - 1][2] == ins[2] and \
                                            s not in _mir_defs(out[pos - 1]):
                                        pos -= 1
                                    else:
                                        break
                            out.insert(pos, ("halo", h, s))
                            # positions after pos moved by one
                            for y in last_def:
                                if last_def[y] >= pos and y != s:
                                    last_def[y] += 1
                            for y in lastrd if _multi() else ():
                                if lastrd[y] >= pos:
                                    lastrd[y] += 1
                            pushed[s] = h
                        h = pushed[s]
                        lastrd[s] = len(out)
                    parts.append((s, h))
                ins = ("gather", ins[1], ins[2], parts)
            out.append(ins)
            for d in _mir_defs(ins):
                pushed.pop(d, None)
                last_def[d] = len(out)
        self.mir = out

    # ---- tile allocation
    def _allocate(self):
        mir = self.mir
        n = len(mir)
        ud, reg_list, reg_id, lin_b, lout_b = _liveness_bits(mir)
        R = len(reg_list)
        tiles = set(reg_list)
        live0 = set()
        if n:
            m0 = lin_b[0]
            while m0:
                lsb = m0 & -m0
                live0.add(reg_list[lsb.bit_length() - 1])
                m0 ^= lsb
        # precompute per-register metadata once
        wide = self.lay.wide
        space = self.space
        ext = self.ext
        Ts = self.Ts
        T = self.T
        is_vec_arr = [False] * R
        size_arr = [1] * R
        is_pool = [False] * R
        cls_arr = [0] * R
        is_halo = [False] * R
        non_halo_mask = 0
        halos = set()
        for idx_r, r in enumerate(reg_list):
            if type(r) is tuple:
                is_halo[idx_r] = True
                halos.add(r)
            else:
                non_halo_mask |= 1 << idx_r
                if type(r) is int and space[r].name in wide:
                    is_vec_arr[idx_r] = True
                    sz = max(1, ext[r]) if r in ext else Ts[space[r].name]
                    size_arr[idx_r] = sz
                    if T > 1:
                        is_pool[idx_r] = True
                        cls_arr[idx_r] = sz

        adj_b = [0] * R
        asym_b = [0] * R
        for (u, d), lo in zip(ud, lout_b):
            if lo and d:
                for x in d:
                    if x != "__anchor__":
                        xi = reg_id[x]
                        asym_b[xi] |= lo
        # a fused run: pass t touches tile t of every vector it reads or writes, and a one-tile scratch value dies in
        # the pass that made it, so two values share a home unless their spans in the pass overlap (a block may read
        # one and write the other). A value live into the run starts before it, one live out of it ends after it,
        # and one read shifted (lds reads the neighbouring tiles, written in other passes) spans the whole run
        span_homes = self.span_homes
        for i, ins in enumerate(mir):
            if ins[0] == "seg":
                k = len(ins[1])
                span = {r: (-1, -1) for r in ud[i][0] if type(r) is not tuple and r != "__anchor__"}
                for j, x in enumerate(ins[1]):
                    ds = [r for r in _mir_defs(x) if r != "__anchor__" and type(r) is not tuple]
                    if len(ds) > 1:
                        dm = 0
                        for a in ds:
                            dm |= 1 << reg_id[a]
                        for a in ds:
                            adj_b[reg_id[a]] |= dm
                    for r in _mir_uses(x) + ds:
                        if r != "__anchor__" and type(r) is not tuple:
                            if r in span:
                                s0, s1 = span[r]
                                if j > s1:
                                    span[r] = (s0, j)
                            else:
                                span[r] = (j, j)
                    for u in x[1]:
                        if u[0] == "lds":
                            if u[2] != "__anchor__":
                                span[u[2]] = (-1, k)
                        elif u[0] == "ldr":      # pseg: the reader builds the page from any tile of its sources
                            if u[2] is not None and u[2] != "__anchor__":
                                span[u[2]] = (-1, k)
                            for y, _ in u[5]:
                                if y != "__anchor__":
                                    span[y] = (-1, k)
                lo_i = lout_b[i]
                all_mask = 0
                by_cls = {}
                plain_ris = []
                for r, (s0, s1) in span.items():
                    ri = reg_id[r]
                    bit = 1 << ri
                    all_mask |= bit
                    if lo_i & bit:
                        s1 = k
                    if space[r] is SCRATCH:
                        by_cls.setdefault(0, []).append((ri, bit, s0, s1))
                    elif span_homes and is_vec_arr[ri]:
                        vsz = size_arr[ri]
                        if vsz > 0:
                            by_cls.setdefault(vsz, []).append((ri, bit, s0, s1))
                        else:
                            plain_ris.append(ri)
                    else:
                        plain_ris.append(ri)
                for ri in plain_ris:
                    adj_b[ri] |= all_mask
                for items in by_cls.values():
                    if len(items) == 1:
                        adj_b[items[0][0]] |= all_mask
                        continue
                    # Non-overlapping pairs within the same class satisfy a1 <= b0 or b1 <= a0.
                    # Sweep endpoints to build each item's non-overlap mask in O(m log m).
                    by_end = sorted(items, key=lambda it: it[3])
                    by_start = sorted(items, key=lambda it: it[2])
                    n_it = len(items)
                    # ended_before[idx] = mask of items with end <= start of by_start[idx]
                    non_ov = {}
                    m_ended = 0
                    p = 0
                    for ri, bit, s0, s1 in by_start:
                        while p < n_it and by_end[p][3] <= s0:
                            m_ended |= by_end[p][1]
                            p += 1
                        non_ov[ri] = m_ended
                    # symmetric: started_after = mask of items with start >= end of by_end[idx]
                    m_started = 0
                    q = n_it - 1
                    for ri, bit, s0, s1 in reversed(by_end):
                        while q >= 0 and by_start[q][2] >= s1:
                            m_started |= by_start[q][1]
                            q -= 1
                        adj_b[ri] |= all_mask & ~(non_ov[ri] | m_started)
        # a gather, shifted load, or patched reader page never runs in place: N/UNPACK reads arbitrary tiles of its
        # source while PACK/BRISC writes destination tiles.
        for ins in mir:
            op = ins[0]
            if op == "gather":
                di = reg_id[ins[1]]
                bit_d = 1 << di
                md = 0
                for src, _ in ins[3]:
                    if src != ins[1]:
                        si = reg_id[src]
                        md |= 1 << si
                        adj_b[si] |= bit_d
                adj_b[di] |= md
            elif op == "blk":
                dsts = [r for _, r in ins[2] if type(r) is not tuple]
                if dsts:
                    nonlocal_srcs = set()
                    for u in ins[1]:
                        u0 = u[0]
                        if u0 == "lds" and u[2] != "__anchor__":
                            nonlocal_srcs.add(u[2])
                        elif u0 == "ldr" and (u[3] or u[4] is not None or u[5]):
                            if u[2] is not None and u[2] != "__anchor__":
                                nonlocal_srcs.add(u[2])
                            for y, _ in u[5]:
                                if y != "__anchor__":
                                    nonlocal_srcs.add(y)
                    if nonlocal_srcs:
                        sm = 0
                        dm = 0
                        for src in nonlocal_srcs:
                            sm |= 1 << reg_id[src]
                        for d in dsts:
                            di = reg_id[d]
                            dm |= 1 << di
                            adj_b[di] |= sm
                        for src in nonlocal_srcs:
                            adj_b[reg_id[src]] |= dm
        # everything live at entry (preloaded consts, state, masks) is live together
        entry = sorted(x for x in (live0 | set(self.pre)) & tiles if type(x) is int)
        if len(entry) > 1:
            entry_mask = 0
            for a in entry:
                entry_mask |= 1 << reg_id[a]
            for a in entry:
                adj_b[reg_id[a]] |= entry_mask
        # the fold tiles keep their zero lanes: nothing else may ever use them
        fold_mask = 0
        for r in self.fold:
            if r in reg_id:
                ri = reg_id[r]
                adj_b[ri] |= non_halo_mask
                fold_mask |= 1 << ri
        if fold_mask:
            for idx_r in range(R):
                if not is_halo[idx_r]:
                    adj_b[idx_r] |= fold_mask
        # merge asymmetric d -> live_out edges and symmetrize once via 8x8 uint64 bit-matrix transpose
        if R >= 64:
            nb = (R + 7) // 8
            padR = nb * 8
            buf = b"".join(m.to_bytes(nb, "little") for m in asym_b)
            arr = np.zeros((padR, nb), np.uint8)
            arr[:R] = np.frombuffer(buf, np.uint8).reshape(R, nb)
            B = np.ascontiguousarray(arr.reshape(nb, 8, nb).transpose(0, 2, 1)).view(np.uint64).ravel()
            t = (B ^ (B >> np.uint64(7))) & np.uint64(0x00AA00AA00AA00AA)
            B ^= t ^ (t << np.uint64(7))
            t = (B ^ (B >> np.uint64(14))) & np.uint64(0x0000CCCC0000CCCC)
            B ^= t ^ (t << np.uint64(14))
            t = (B ^ (B >> np.uint64(28))) & np.uint64(0x00000000F0F0F0F0)
            B ^= t ^ (t << np.uint64(28))
            arrT = np.ascontiguousarray(B.view(np.uint8).reshape(nb, nb, 8).transpose(1, 2, 0)).reshape(padR, nb)[:R]
            arr[:R] |= arrT
            sym = arr[:R].tobytes()
            for xi in range(R):
                adj_b[xi] = (adj_b[xi] | int.from_bytes(sym[xi * nb:(xi + 1) * nb], "little")) & ~(1 << xi)
        else:
            for xi in range(R):
                m = asym_b[xi] & ~(1 << xi)
                if m:
                    adj_b[xi] |= m
                    bit_x = 1 << xi
                    while m:
                        lsb = m & -m
                        adj_b[lsb.bit_length() - 1] |= bit_x
                        m ^= lsb
            for xi in range(R):
                adj_b[xi] &= ~(1 << xi)
        deg = [m.bit_count() for m in adj_b]

        # pools by tile count: one-tile registers in slots 0.., then vectors in slots of their own tile count (T-tile
        # slots first, then each narrower multigrid size), so a one-tile coarse value never takes a T-tile slot
        slot = {}
        entry_set = set(entry)
        rest = [r for r in reg_list if r not in entry_set and not is_halo[reg_id[r]]]
        if getattr(self.prog, "amg", False) or self.wplace >= 3:
            labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
            back = [(labels[ins[-1]], j) for j, ins in enumerate(mir) if ins[0] in ("jump", "jumpif") and labels[ins[-1]] < j]
            inner = [(i, j) for i, j in back if not any((a, b) != (i, j) and i <= a and b <= j for a, b in back)]
            non_pool_mask = 0
            for idx_r in range(R):
                if not is_halo[idx_r] and not is_pool[idx_r]:
                    non_pool_mask |= 1 << idx_r
            if self.wplace >= 3:
                trips = getattr(self.prog, "trips", {})
                passes = np.ones(len(mir))
                for j, ins in enumerate(mir):
                    if ins[0] in ("jump", "jumpif") and labels[ins[-1]] < j:
                        passes[labels[ins[-1]]:j + 1] *= trips.get(ins[-1], 10)
                sm_w = Counter()
                for i, j in inner:
                    w = float(passes[i])
                    m = 0
                    for k in range(i, j + 1):
                        m |= lin_b[k] | lout_b[k]
                    m &= non_pool_mask
                    while m:
                        lsb = m & -m
                        sm_w[reg_list[lsb.bit_length() - 1]] += w
                        m ^= lsb
                for r in self.fold:
                    sm_w[r] += 1e12
                e_ord = sorted(entry, key=lambda r: (0 if not is_pool[reg_id[r]] else 1, -sm_w[r], r))
                order = e_ord + sorted(rest,
                                       key=lambda r: (0 if not is_pool[reg_id[r]] and sm_w[r] > 0 else 1, -sm_w[r], -deg[reg_id[r]], r))
            else:
                in_loop_mask = 0
                for r in self.fold:
                    if r in reg_id:
                        in_loop_mask |= 1 << reg_id[r]
                for i, j in inner:
                    for k in range(i, j + 1):
                        in_loop_mask |= lin_b[k] | lout_b[k]
                in_loop_mask &= non_pool_mask
                order = entry + sorted(rest,
                                       key=lambda r: (0 if (in_loop_mask & (1 << reg_id[r])) else 1, -deg[reg_id[r]]))
        else:
            order = entry + sorted(rest, key=lambda r: -deg[reg_id[r]])

        color_members = defaultdict(list)
        for r in order:
            ri = reg_id[r]
            am = adj_b[ri]
            cm = color_members[cls_arr[ri]]
            c = 0
            n_cm = len(cm)
            while c < n_cm and (am & cm[c]):
                c += 1
            if c == n_cm:
                cm.append(1 << ri)
            else:
                cm[c] |= 1 << ri
            slot[r] = c
        nsmall = len(color_members.get(0, ()))
        if self.zero_tiles and self.T <= 64:
            # zero tiles for the dense gathers (encode.py use_twin): never written, at the top of the one-tile pool and
            # every 63 tiles below it, so every pool tile has one within the 16-bit reach of a dense index. Over 64
            # tiles a vector the gather entries are wide and run_mesh turns the dense tables off: no zero tiles
            nz = 1
            while nsmall + nz - 1 - 63 * (nz - 1) > 63:
                nz += 1
            top = nsmall + nz - 1
            self.ztiles = sorted(top - 63 * k for k in range(nz))
            pos = [p for p in range(nsmall + nz) if p not in self.ztiles]
            slot = {r: (pos[c] if not is_pool[reg_id[r]] and cls_arr[reg_id[r]] == 0 else c) for r, c in slot.items()}
            nsmall += nz
        sizes = sorted((cr for cr in color_members if cr != 0), reverse=True)
        gid, self.vsize0 = {}, []
        for sz in sizes:
            for c in range(len(color_members[sz])):
                gid[sz, c] = len(self.vsize0)
                self.vsize0.append(sz)
        voff = np.concatenate([[0], np.cumsum(self.vsize0)]).astype(int)
        phys = {r: (nsmall + int(voff[gid[cls_arr[reg_id[r]], c]]) if is_pool[reg_id[r]] else c) for r, c in slot.items()}
        assert not [i[1] for i in mir if i[0] == "gather" for x, _ in i[3] if x != i[1] and phys[x] == phys[i[1]]], \
            "a gather shares a tile with its source"
        self.ntiles = nsmall + int(voff[-1])
        self.nsmall, self.nvec = nsmall, len(self.vsize0)
        self.vslots = [(nsmall + int(o), sz) for o, sz in zip(voff, self.vsize0)]
        # fixed tiles: the anchor and the two zeroed fold tiles per parity.
        wr = {r for _, d in ud for r in d}
        ro = sorted(phys[r] for r in self.pre if r in phys and not is_pool[reg_id[r]] and r not in wr and r not in self.fold)
        assert nsmall > 0
        phys["__anchor__"] = ro[0] if ro else 0
        # halo slots, colored per plan into disjoint ranges: a slot's credit and data counters assume one sender set
        plan = {h: self.maps.plan_of[space[self.halo_regs[h[1]]].name] for h in halos}
        hphys, base = {}, 0
        for q in range(len(self.maps.plans)):
            hq = [h for h in halos if plan[h] == q]
            hcm = []
            for h in sorted(hq, key=lambda r: -deg[reg_id[r]]):
                hi = reg_id[h]
                am = adj_b[hi]
                c = 0
                n_cm = len(hcm)
                while c < n_cm and (am & hcm[c]):
                    c += 1
                if c == n_cm:
                    hcm.append(1 << hi)
                else:
                    hcm[c] |= 1 << hi
                hphys[h] = base + c
            base += len(hcm)
        self.halo_plan = {hphys[h]: plan[h] for h in halos}
        # diagnostic: the MIR point holding the most plan-0 (finest) halo registers live, and where they were defined
        plan0_mask = 0
        for h in halos:
            if plan[h] == 0:
                plan0_mask |= 1 << reg_id[h]
        cnt = [(lo & plan0_mask).bit_count() for lo in lout_b] if plan0_mask else [0] * n
        i0 = int(np.argmax(cnt)) if cnt else 0
        hdef = {x: j for j, (u, d) in enumerate(ud) for x in d if x in halos}
        pa = getattr(self.prog, "phase_at", {})
        ph = [pa[ins[1]] for ins in mir[:i0 + 1] if ins[0] == "label" and ins[1] in pa]
        peak_h = []
        if n and plan0_mask:
            mh = lout_b[i0] & plan0_mask
            while mh:
                lsb = mh & -mh
                peak_h.append(reg_list[lsb.bit_length() - 1])
                mh ^= lsb
        self.halo_peak = (max(cnt, default=0), i0, sorted(hdef.get(x, -1) for x in peak_h),
                          ph[-1] if ph else None)
        self.halo_peak_readers = sorted((hdef.get(x, -1), self.halo_regs[x[1]], [j for j, (u, _) in enumerate(ud) if x in u])
                                        for x in peak_h)
        self.nhalo = max(hphys.values()) + 1 if hphys else 0
        assert self.nhalo <= NH, f"{self.nhalo} halo slots (hcnt[{NH}] on device)"
        if len(self.maps.plans) > 1:
            sz_list = [self.maps.hmax_q[self.halo_plan.get(s, 0)] for s in range(self.nhalo)]
            inter = [set() for _ in range(self.nhalo)]
            halo_mask = 0
            for h in halos:
                halo_mask |= 1 << reg_id[h]
            for h in halos:
                hs = hphys[h]
                m = adj_b[reg_id[h]] & halo_mask
                while m:
                    lsb = m & -m
                    ys = hphys[reg_list[lsb.bit_length() - 1]]
                    if ys != hs:
                        inter[hs].add(ys)
                    m ^= lsb
            at = {}
            for s in sorted(range(self.nhalo), key=lambda s: -sz_list[s]):
                o = 0
                for lo, hi in sorted((at[t], at[t] + sz_list[t]) for t in inter[s] if t in at):
                    if o + sz_list[s] <= lo:
                        break
                    o = max(o, hi)
                at[s] = o
            self.hoff = [at[s] for s in range(self.nhalo)]
            self.hwords_plan = sum(sz_list)
            self.hwords = max([at[s] + sz_list[s] for s in at], default=1)
        else:
            self.hoff = [s * self.maps.hmax for s in range(self.nhalo + 1)]
            self.hwords = self.hwords_plan = max(self.hoff[-1], 1)
        self.phys, self.hphys = phys, hphys
        self._adj_bits, self._reg_id, self._reg_list = adj_b, reg_id, reg_list
        self._adj_cache = None
        self.live_entry = live0
        # one-tile registers alive beside the multigrid setup at its widest.
        one_coarse_mask = 0
        one_noncoarse_mask = 0
        for r in slot:
            ri = reg_id[r]
            if type(r) is int and not is_pool[ri] and space[r] is not SCRATCH:
                if space[r].name.startswith("amg"):
                    one_coarse_mask |= 1 << ri
                else:
                    one_noncoarse_mask |= 1 << ri
        if lin_b:
            best_i = 0
            if one_coarse_mask:
                best_c = -1
                for idx_i, lb in enumerate(lin_b):
                    c = (lb & one_coarse_mask).bit_count()
                    if c > best_c:
                        best_c, best_i = c, idx_i
            self.beside_setup = (lin_b[best_i] & one_noncoarse_mask).bit_count()
        else:
            self.beside_setup = 0

    @staticmethod
    def _loop_regions(mir):
        """Single-entry single-exit innermost loop regions: list of (i, j, lo, hi) sorted by i."""
        labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
        jumps = {k: labels[ins[-1]] for k, ins in enumerate(mir) if ins[0] in ("jump", "jumpif")}
        back = [(t, k) for k, t in jumps.items() if t < k]
        inner = [(i, j) for i, j in back if not any((a, b) != (i, j) and i <= a and b <= j for a, b in back)]
        out = []
        for i, j in sorted(inner):
            hi = max([t for k, t in jumps.items() if i <= k <= j] + [j])         # the last exit label
            lo = min([k for k, t in jumps.items() if k < i and i <= t <= hi] + [i])   # the first jump that skips the loop
            if any((lo <= k <= hi) != (lo <= t <= hi) for k, t in jumps.items()) or mir[hi][0] not in ("label", "jumpif"):
                continue
            out.append((i, j, lo, hi))
        return out

    def _split_loops(self, l1_vec, cold=False):
        """lsplit: free the L1 colours that values merely live across a Krylov loop hold while it runs. A written vector
        with an L1 colour that the solve neither reads nor writes is copied to a new register in front of it and back
        behind it: in between it is dead, so the loop's own vectors can take its colour, and the copy (two uses) goes
        to DRAM. That is T pages out and T back per solve, nothing per pass. The region is the innermost loop widened
        to its exits and to the jumps that skip it (label LOOP .. label END, from the first jump to END): one way in
        at the top, one way out at the bottom, or the loop is left alone. Only for a loop with a vector the placement
        without the split left in DRAM (the U, k, omega solves: the other velocity components held colours through
        each of them, unused). cold (lsplit 2): a colour holder the region does touch, but less often than a vector the
        trial left in DRAM, is split the same way and the region works on the copy (the solution of a BiCGStab solve
        is read and written once a pass and is a state register that holds a colour everywhere else: U_y and U_z had
        3 L1 homes in their own solves where U_x, whose state register lost the colour, had 16). Only when every touch
        in the region is a plain block load or a block result. Data movement only: same values. Returns the number
        of (loop, register) splits."""
        if l1_vec is None or self.T == 1:
            self._lsplit_reusable = False
            return 0
        snap = self._snap()
        self._place(l1_vec)          # trial: who holds a colour without the split
        isv = lambda r: isinstance(r, int) and self.is_vec(r)
        l1 = {r for r in self.phys if isv(r) and r not in self.dram and self.phys[r] >= self.nsmall and r not in self.span_held}
        dram = set(self.dram)
        placed_state = (
            self._snap(),
            list(self.space),
            self.dram, self.alias, self.ndram, self.hpages, self.dslots,
            self.ovl, self.ovdev, self.ovwid, self.locmap,
            self.span_held, self.span_src,
        )
        self._restore(snap)
        mir = self.mir
        ud, reg_list, _, lin_b, _ = _liveness_bits(mir)
        def _live_in_at(idx):
            m = lin_b[idx]
            out = set()
            while m:
                lsb = m & -m
                out.add(reg_list[lsb.bit_length() - 1])
                m ^= lsb
            return out
        touch = lambda ins: [r for x in (ins[1] if ins[0] == "seg" else [ins]) for r in _mir_uses(x) + _mir_defs(x)]
        writes = {r for ins in mir if ins[0] != "fetch" for r in _mir_defs(ins)}
        fetched = getattr(self, "fetched_from", {})
        front, behind, n = defaultdict(list), defaultdict(list), 0
        for i, j, lo, hi in self._loop_regions(mir):
            if not {r for ins in mir[i:j + 1] for r in touch(ins)} & dram:
                continue
            cnt = Counter(r for ins in mir[lo:hi + 1] for r in touch(ins))
            ok = lambda r: isv(r) and r in l1 and r in writes and r not in fetched and not self.space[r].stack
            lin_lo = _live_in_at(lo)
            ren = {}
            if cold:
                hot = max((k for r, k in cnt.items() if isv(r) and r in dram), default=0)
                flat = [x for ins in mir[lo:hi + 1] for x in (ins[1] if ins[0] == "seg" else [ins])]
                plain = lambda x, r: x[0] == "blk" and all(u[0] == "ld" or r not in _mir_uses(("blk", [u], [])) for u in x[1])
                ren = {r: None for r in lin_lo if ok(r) and 0 < cnt[r] < hot
                       and all(plain(x, r) for x in flat if r in _mir_uses(x) or r in _mir_defs(x))}
            for r in sorted(r for r in lin_lo if ok(r) and (cnt[r] == 0 or r in ren)):
                c = self._tmp(self.space[r])
                if r in self.ext:
                    self.ext[c] = self.ext[r]
                front[lo].append(("blk", [("ld", 0, r)], [(0, c)]))
                behind[hi].append(("blk", [("ld", 0, c)], [(0, r)]))
                if r in ren:
                    ren[r] = c
                n += 1
            if ren:
                mir[lo:hi + 1] = [_rename_regs(ins, ren) for ins in mir[lo:hi + 1]]
        if n:
            self._lsplit_reusable = False
            self.mir = [x for k, ins in enumerate(mir) for x in front.get(k, []) + [ins] + behind.get(k, [])]
        else:
            self.space = placed_state[1]
            self._restore(placed_state[0])
            (self.dram, self.alias, self.ndram, self.hpages, self.dslots,
             self.ovl, self.ovdev, self.ovwid, self.locmap,
             self.span_held, self.span_src) = placed_state[2:]
            self._lsplit_pre_snap = snap
            self._lsplit_reusable = True
        return n

    def _wplace_color(self, l1_vec, first=(), keep_l1=()):
        """Weighted per-register colouring (wplace >= 1). Registers in `first` are coloured ahead of weight order
        (never overlaid on one-tile slots), so non-interfering span copies share colour 0 deterministically.
        Registers in `keep_l1` (from --span 3's trial placement) keep priority right after `first` so span-copy
        reads cannot promote another register above them and cause spurious DRAM halos."""
        mir, phys, T = self.mir, self.phys, self.T
        adj_b, reg_id = self._adj_bits, self._reg_id
        wide = self.lay.wide
        space = self.space
        ext = self.ext
        Ts = self.Ts
        vec_set = {r for r in phys if type(r) is int and space[r].name in wide}
        size_map = {r: (max(1, ext[r]) if r in ext else Ts[space[r].name]) for r in vec_set}
        vec_mask = 0
        for r in vec_set:
            vec_mask |= 1 << reg_id[r]
        isv = vec_set.__contains__
        wkey = (id(adj_b), id(reg_id), len(mir))
        wcache = getattr(self, "_wplace_wcache", None)
        if wcache is not None and wcache[0] == wkey:
            passes, depth, rweight, nread, wr, inplace = wcache[1]
        else:
            # a use weighs the passes its loops typically make: the trace's hint per loop (a pressure solve runs hundreds,
            # a smoother a few), 10 for a loop without one; this picks what lives in L1 and never changes results
            labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
            trips = getattr(self.prog, "trips", {})
            passes = np.ones(len(mir))
            depth = np.zeros(len(mir), dtype=int)
            for j, ins in enumerate(mir):
                if ins[0] in ("jump", "jumpif") and labels[ins[-1]] < j:
                    passes[labels[ins[-1]]:j + 1] *= trips.get(ins[-1], 10)
                    depth[labels[ins[-1]]:j + 1] += 1
            gmult = 10 if _multi() else 1
            rweight = Counter()
            for j, ins in enumerate(mir):
                op = ins[0]
                pj = passes[j]
                if op == "blk" or op == "seg":
                    for b in ((ins,) if op == "blk" else ins[1]):
                        for u in b[1]:
                            u0 = u[0]
                            if u0 == "ld" or u0 == "lds":
                                r = u[2]
                                if r in vec_set:
                                    rweight[r] += pj
                            elif u0 == "ldr":
                                r = u[2]
                                if r in vec_set:
                                    rweight[r] += gmult * pj
                                for y, _ in u[5]:
                                    if y in vec_set:
                                        rweight[y] += gmult * pj
                        for _, r in b[2]:
                            if r in vec_set:
                                rweight[r] += pj
                elif op == "gather":
                    r = ins[1]
                    if r in vec_set:
                        rweight[r] += pj
                    for x, _ in ins[3]:
                        if x in vec_set:
                            rweight[x] += gmult * pj
                elif op == "halo":
                    r = ins[2]
                    if r in vec_set:
                        rweight[r] += pj
            nread = Counter(r for ins in mir for r in set(_mir_uses(ins)))
            wr = {r for ins in mir if ins[0] != "fetch" for r in _mir_defs(ins)}
            inplace = {r for r in getattr(self, "fetched_from", {}) if r not in wr and nread[r] <= 1}
            self._wplace_wcache = (wkey, (passes, depth, rweight, nread, wr, inplace))
        first_s = set(first)
        keep_set = set(keep_l1) - first_s
        vslot, col, dcol = {}, {}, {}
        has_amg = getattr(self.prog, "amg", False)

        def _color_dram(r, dcol_masks):
            n = size_map[r]
            ri = reg_id[r]
            am = adj_b[ri]
            dm = dcol_masks[n]
            d = 0
            nd = len(dm)
            while d < nd and (am & dm[d]):
                d += 1
            if d == nd:
                dm.append(1 << ri)
            else:
                dm[d] |= 1 << ri
            dcol[r] = vslot[r] = (n, d)

        if self.wplace >= 3:
            cands = [r for r in vec_set if r not in inplace and r not in first_s]
            in_loop = set()
            for j, ins in enumerate(mir):
                if depth[j] <= 1:
                    continue
                op = ins[0]
                if op == "blk" or op == "seg":
                    for b in ((ins,) if op == "blk" else ins[1]):
                        for u in b[1]:
                            u0 = u[0]
                            if u0 == "ld" or u0 == "lds":
                                if u[2] is not None:
                                    in_loop.add(u[2])
                            elif u0 == "ldr":
                                if u[2] is not None:
                                    in_loop.add(u[2])
                                for y, _ in u[5]:
                                    in_loop.add(y)
                        for _, r in b[2]:
                            in_loop.add(r)
                elif op == "gather":
                    in_loop.add(ins[1])
                    for x, _ in ins[3]:
                        in_loop.add(x)
                elif op == "halo":
                    in_loop.add(ins[2])
            tile_w = {r: rweight[r] * min(size_map[r], T) for r in cands}
            vdeg = {r: (adj_b[reg_id[r]] & vec_mask).bit_count() for r in cands}
            key = lambda r: (
                0 if r in in_loop else 1 if r in keep_set else 2,
                -tile_w[r] if r in in_loop else -tile_w[r] / (1.0 + vdeg[r]),
                -tile_w[r],
                str(r),
            )
            order = sorted(cands, key=key)
            dcol_masks = defaultdict(list)
            if has_amg:
                ovl = self._overlay(sorted(first_s, key=str) + order, T, isv, l1_vec, first=first_s)
                ns = self.nsmall
                need_end = max((o + min(size_map[r], T) for r, o in ovl.items()), default=ns)
                ncol = max(0, -(-(need_end - ns) // T))
                pure = set()
                for c in range(ncol):
                    lo, hi = ns + c * T, ns + (c + 1) * T
                    touch = [r for r, o in ovl.items() if o < hi and o + min(size_map[r], T) > lo]
                    if touch and all(ovl[r] == lo and ovl[r] + min(size_map[r], T) <= hi for r in touch):
                        pure.add(c)
                for r in list(ovl):
                    o = ovl[r]
                    if o >= ns and (o - ns) % T == 0 and (o - ns) // T in pure:
                        col[r] = vslot[r] = (o - ns) // T
                        del ovl[r]
                    else:
                        vslot[r] = ("ovl", o)
                for r in sorted(first_s, key=str) + order:
                    if r not in vslot:
                        _color_dram(r, dcol_masks)
                keep = list(range(ncol))
            else:
                ovl_order = sorted(cands, key=lambda r: (0 if r in in_loop else 1, -tile_w[r], str(r)))
                ovl = self._overlay(ovl_order, T, isv)
                l1_col_masks = [0] * l1_vec
                for r in sorted(first_s, key=str) + order:
                    if r in ovl:
                        vslot[r] = ("ovl", ovl[r])
                        continue
                    ri = reg_id[r]
                    am = adj_b[ri]
                    c = next((c for c in range(l1_vec) if not (am & l1_col_masks[c])), None)
                    if c is not None:
                        l1_col_masks[c] |= 1 << ri
                        col[r] = vslot[r] = c
                    else:
                        _color_dram(r, dcol_masks)
                keep = list(range(1 + max(col.values(), default=-1)))
        elif self.wplace >= 2 and has_amg:
            order = sorted((r for r in vec_set if r not in inplace), key=lambda r: (-rweight[r], str(r)))
            ovl = self._overlay(order, T, isv, l1_vec, first=first_s)
            ns = self.nsmall
            need_end = max((o + min(size_map[r], T) for r, o in ovl.items()), default=ns)
            ncol = max(0, -(-(need_end - ns) // T))
            pure = set()
            for c in range(ncol):
                lo, hi = ns + c * T, ns + (c + 1) * T
                touch = [r for r, o in ovl.items() if o < hi and o + min(size_map[r], T) > lo]
                if touch and all(ovl[r] == lo and ovl[r] + min(size_map[r], T) <= hi for r in touch):
                    pure.add(c)
            for r in list(ovl):
                o = ovl[r]
                if o >= ns and (o - ns) % T == 0 and (o - ns) // T in pure:
                    col[r] = vslot[r] = (o - ns) // T
                    del ovl[r]
                else:
                    vslot[r] = ("ovl", o)
            dcol_masks = defaultdict(list)
            for r in order:
                if r not in vslot:
                    _color_dram(r, dcol_masks)
            keep = list(range(ncol))
        else:
            order = sorted((r for r in vec_set if r not in inplace and r not in first_s),
                           key=lambda r: (-rweight[r], str(r)))
            ovl = self._overlay(order, T, isv) if self.wplace >= 2 else {}
            l1_col_masks = [0] * l1_vec
            dcol_masks = defaultdict(list)
            for r in sorted(first_s, key=str) + order:
                if r in ovl:
                    vslot[r] = ("ovl", ovl[r])
                    continue
                ri = reg_id[r]
                am = adj_b[ri]
                c = next((c for c in range(l1_vec) if not (am & l1_col_masks[c])), None)
                if c is not None:
                    l1_col_masks[c] |= 1 << ri
                    col[r] = vslot[r] = c
                else:
                    _color_dram(r, dcol_masks)
            keep = list(range(1 + max(col.values(), default=-1)))
        vsize = {c: T for c in keep}
        vsize.update({c: c[0] for c in set(dcol.values())})
        dslot = {c: i for i, c in enumerate(sorted(set(dcol.values()), key=lambda c: (-c[0], c[1])))}
        return vslot, col, dcol, ovl, keep, vsize, dslot

    # ---- DRAM homes. With l1_vec set (and T > 1), only that many vector slots stay in L1; the rest live in DRAM, each
    # as many pages per core as its widest register's tiles, packed: phys DBASE + the slot's tile offset, page core *
    # hpages + offset + tile. A DRAM-homed fetched constant is read in place from its DRAM constant pages (phys KBASE +
    # the constant's tile offset coff, page core * cpages + offset + tile; no fetch). Compute reaches a DRAM vector only through rings: a
    # load becomes ("ldr", slot, reg, shift, mid, halos), whose page the reader (agent N) builds (the source tile
    # read at the shift, or zeros, then the gather residue of map `mid` patched in), and a store goes to the writer
    # (agent B). A split gather (offset/zero block + residue gather) touching a DRAM vector becomes one ldr block.
    def _place(self, l1_vec):
        self.dram, self.alias, self.ndram, self.hpages, self.dslots = set(), {}, 0, 0, []
        self.ovl, self.ovdev, self.ovwid, self.locmap = {}, {}, {}, {}
        self.span_held, self.span_src = set(), {}
        vsize = self.vsize0
        self.vslots = [(self.nsmall + o, n) for o, n in zip(np.cumsum([0] + vsize[:-1]), vsize)] if vsize else []
        # l1_vec counts T-tile slots: a budget of l1_vec * T tiles, so narrower multigrid slots pack more per budget
        if l1_vec is None or self.T == 1 or l1_vec * self.T >= sum(vsize):
            return
        mir, phys, T = self.mir, self.phys, self.T
        isv = lambda r: r != "__anchor__" and not isinstance(r, tuple) and self.is_vec(r)
        span3 = self.span >= 3 and l1_vec >= 1
        if span3:
            # --span 3: the span shares colour 0 with the Krylov loops (no extra L1 slot). A trial placement with
            # l1_vec - 1 colours finds the DRAM-homed vectors outside loops; _span_fill inserts unpinned copies only
            # outside innermost loop regions; _allocate builds exact interference with those copies; final colouring
            # places all span copies first into colour 0 and colours everything else around them (both colours free
            # inside Krylov loops where no span copy is live). Final colouring with span_held pinned to colour 0 can
            # evict a register that the trial kept in L1; iterate D0 to a fixed point so no outside-loop DRAM vector
            # misses the L1 span.
            assert self.wplace, "--span 3 needs --wplace"
            mir0, space0, ext0, phys0 = list(mir), list(self.space), dict(self.ext), dict(phys)
            _, col0, _, ovl0, _, _, _ = self._wplace_color(l1_vec - 1)
            writes0 = {r for ins in mir0 if ins[0] != "fetch" for r in _mir_defs(ins)}
            D0 = {r for r in phys0 if isv(r) and r not in ovl0 and r not in col0}
            skip = {k for _, _, lo, hi in self._loop_regions(mir0) for k in range(lo, hi + 1)}
            prev_alloc = None
            for it in range(4):
                self.mir, self.space, self.ext, self.phys = list(mir0), list(space0), dict(ext0), dict(phys0)
                alias0 = {r for r in D0 if r in self.fetched_from and r not in writes0}
                mir = self._span_fill(self.mir, D0, None, alias=alias0, skip=skip)
                if self.span_held or it > 0:
                    self.mir = mir
                    if prev_alloc is not None and mir == prev_alloc[0] and self.space == prev_alloc[1] and self.ext == prev_alloc[2]:
                        self._restore(prev_alloc[3])
                    else:
                        self._allocate()
                        prev_alloc = (list(self.mir), list(self.space), dict(self.ext), self._snap())
                    mir, phys = self.mir, self.phys
                else:
                    phys = self.phys
                vslot_d, col, dcol, ovl, keep, vsize, dslot = self._wplace_color(
                    l1_vec, first=self.span_held, keep_l1=(set(col0) - D0) if self.wplace >= 3 else ())
                assert all(col.get(h) == 0 or ovl.get(h) == self.nsmall for h in self.span_held), \
                    "span 3: a span copy missed colour 0"
                evicted = {r for r in phys0 if isv(r) and r not in ovl and r not in col and r not in D0}
                if not evicted:
                    break
                D0 |= evicted
            vslot = vslot_d.get
        elif self.wplace:
            vslot_d, col, dcol, ovl, keep, vsize, dslot = self._wplace_color(l1_vec)
            vslot = vslot_d.get
        else:
            labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
            trips = getattr(self.prog, "trips", {})
            passes = np.ones(len(mir))
            for j, ins in enumerate(mir):
                if ins[0] in ("jump", "jumpif") and labels[ins[-1]] < j:
                    passes[labels[ins[-1]]:j + 1] *= trips.get(ins[-1], 10)
            rweight = Counter()
            for j, ins in enumerate(mir):
                regs = []
                if ins[0] in ("blk", "seg"):
                    regs = [r for b in ([ins] if ins[0] == "blk" else ins[1])
                            for r in [u[2] for u in b[1] if u[0] in ("ld", "lds", "ldr") and u[2] is not None] +
                            [y for u in b[1] if u[0] == "ldr" for y, _ in u[5]] + [r for _, r in b[2]]]
                elif ins[0] == "gather":
                    regs = [ins[1]] + [x for x, _ in ins[3]]
                elif ins[0] == "halo":
                    regs = [ins[2]]
                for r in regs:
                    if r in phys and isv(r):
                        rweight[r] += passes[j]
            slot_at = {b: c for c, (b, _) in enumerate(self.vslots)}
            vslot = lambda r: slot_at[phys[r]]
            weight = Counter()
            for r, x in rweight.items():
                weight[vslot(r)] += x
            # greedy by weight under the budget: a DRAM use costs vsize pages, so a slot kept in L1 saves weight[c]
            # pages per tile it takes (equal sizes: the l1_vec heaviest slots)
            keep, used = [], 0
            for c in sorted(range(self.nvec), key=lambda c: -weight[c]):
                if used + vsize[c] <= l1_vec * T:
                    keep.append(c)
                    used += vsize[c]
            keep.sort()
            dslot = {c: i for i, c in enumerate(c for c in range(self.nvec) if c not in keep)}
        span = "span" if self.span in (1, 2) else None
        if span:   # one more L1 slot of T tiles that no register is coloured into (_span_fill)
            keep = list(keep) + [span]
            vsize = dict(vsize) if isinstance(vsize, dict) else dict(enumerate(vsize))
            vsize[span] = T
        koff = np.concatenate([[0], np.cumsum([vsize[c] for c in keep])]).astype(int)
        newc = {c: int(koff[i]) for i, c in enumerate(keep)}
        dord = sorted(dslot, key=dslot.get)
        dpos = np.concatenate([[0], np.cumsum([vsize[c] for c in dord])]).astype(int)
        doff = {c: int(dpos[i]) for i, c in enumerate(dord)}
        alias = {}
        writes = set()
        for ins in mir:
            writes |= set(_mir_defs(ins)) - ({ins[1]} if ins[0] == "fetch" else set())
        offs = sorted(set(ovl.values())) if self.wplace >= 2 else []
        off_idx = {o: i for i, o in enumerate(offs)}
        for r in list(phys):
            if r == "__anchor__" or isinstance(r, tuple) or not self.is_vec(r):
                continue
            c = vslot(r)
            if self.wplace >= 2 and r in ovl:
                phys[r] = ovl[r]
                self.ovl[r] = self.nsmall + int(koff[-1]) + T * off_idx[ovl[r]]
            elif c in newc:
                phys[r] = self.nsmall + newc[c]
            elif r in self.fetched_from and r not in writes:
                alias[r] = KBASE + self.coff[self.fetched_from[r]]
                phys[r] = alias[r]
                self.dram.add(r)
            else:
                phys[r] = DBASE + doff[c]
                self.dram.add(r)
        self.ntiles = self.nsmall + int(koff[-1])
        self.nvec, self.ndram, self.hpages = len(newc), len(dslot), _dram_stride(int(dpos[-1]))
        self.dslots = [(DBASE + doff[c], vsize[c]) for c in dslot]
        self.vslots = [(self.nsmall + newc[c], vsize[c]) for c in keep]
        self.alias = alias
        # overlaid colours: memu keeps each in its own array at a virtual base (ovl) past the L1 slots and poisons the
        # one-tile tiles it covers on device (ovdev); syncs treat every tile of an overlapping group as one location
        for r, v in self.ovl.items():
            self.ovdev[v] = phys[r]
        if self.ovl:
            wid = Counter()
            for r in self.ovl:
                wid[phys[r]] = max(wid[phys[r]], min(self.size(r), T))
            self.ovwid = {v: wid[o] for v, o in self.ovdev.items()}
            ivs = [(lo, lo + wid[lo]) for lo in wid]
            ivs += [(b0, b0 + n0) for b0, n0 in self.vslots
                    if any(lo < b0 + n0 and lo + w > b0 for lo, w in wid.items())]
            grp, hi = [], -1
            for lo, end_i in sorted(ivs):
                if lo >= hi:
                    grp.append(lo)
                hi = max(hi, end_i)
                for t in range(lo, end_i):
                    self.locmap[t] = grp[-1]
            self._log("wplace 2: %d vector registers overlaid on one-tile slots (%d offsets), %d stay in %d L1 colours" % (
                len(self.ovl), len(wid), sum(1 for r in phys if r not in self.ovl and isv(r) and r not in self.dram), len(keep)))
        D = self.dram
        if span:
            mir = self._span_fill(mir, D, self.nsmall + newc[span])
        elif span3:
            l1_src = sum(1 for s in self.span_src.values() if s not in D)
            nfill, npage, skipped = self.span_stat
            self._log("span 3: %d gathers read colour 0 (tile %d), %d fills (%d from L1), kept on today's path: %s" % (
                npage, self.nsmall + newc[0] if 0 in newc else self.nsmall, nfill, l1_src,
                ", ".join("%s %d" % kv for kv in sorted(skipped.items())) or "none"))
        spanh = self.span_held if self.span >= 2 else ()   # --span 2|3: a gather from the span is a page for any destination

        def blk(ins, nxt):
            """A block with its DRAM-homed loads made ldr pages: (new block, instructions consumed)."""
            dst = ins[2][0][1] if len(ins[2]) == 1 else None
            u = ins[1][-1]
            split = (dst is not None and u[0] in ("lds", "fill") and
                     (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")))
            src = u[2] if u[0] == "lds" else None
            if split and (dst in D or src in D or src in spanh):
                if nxt is not None and nxt[0] == "gather" and nxt[1] == dst and nxt[2] in self.base:
                    # the split gather's two halves become one page the reader builds
                    return ("blk", [("ldr", 0, src, u[3] if src is not None else 0, nxt[2], nxt[3])], ins[2]), 2
                return ("blk", [("ldr", 0, src, u[3] if src is not None else 0, None, ())], ins[2]), 1
            return ("blk", [("ldr", v[1], v[2], v[3] if v[0] == "lds" else 0, None, ())
                            if v[0] in ("ld", "lds") and v[2] in D else v for v in ins[1]], ins[2]), 1
        out = []
        i = 0
        while i < len(mir):
            ins = mir[i]
            nxt = mir[i + 1] if i + 1 < len(mir) else None
            if ins[0] == "fetch" and ins[1] in alias:
                i += 1
                continue
            if ins[0] == "blk":
                ins, k = blk(ins, nxt)
                if k > 1:
                    out.append(ins)
                    i += k
                    continue
            elif ins[0] == "seg":
                ins = ("seg", [blk(b, None)[0] for b in ins[1]])
            elif ins[0] == "gather" and ins[1] in D:
                # residue only (or never split): the reader patches the gather onto a zero page
                out.append(("blk", [("ldr", 0, None, 0, ins[2], ins[3])], [(0, ins[1])]))
                i += 1
                continue
            out.append(ins)
            i += 1
        self.mir = out

    # ---- span (--span 1): a split gather whose window and whole residue read ONE DRAM-homed vector reads an L1 copy
    # of that vector instead. The copy lives in the span, one reserved L1 slot of T tiles; an ordinary copy block in
    # front of the gather fills it through the reader ring (T pages, what the gather's window read cost) unless the
    # span already holds that vector. The gather is then the single-L1-vector case the dense tables serve
    # (--tabdense), with no window read and no gather-cache miss. The span is dropped at every label and jump and by
    # a store to its vector. A part's halo entries still read the halo page; gathers that mix vectors, in-place
    # constants (narrow would start to round them) and gathers with no window keep today's path. Values are
    # unchanged: the same lanes are read, from a copy. With --span 1 a served gather whose destination is in L1 stays
    # a block and a gather op (two syncs); --span 2 makes it one reader page as well, like the DRAM destinations.
    # With --span 3 the copies are ordinary registers inserted only outside innermost loop regions and coloured first
    # into colour 0, so the span shares colour 0 with the Krylov loops instead of taking an extra L1 slot.
    def _span_fill(self, mir, D, base, alias=None, skip=()):
        if self.gbatch:
            return self._span_fill_gbatch(mir, D, base, alias=alias, skip=skip)
        out, cur, held, nfill, npage, skipped = [], None, None, 0, 0, Counter()
        alias = self.alias if alias is None else alias
        has_amg = getattr(self.prog, "amg", False)
        self.span_held, self.span_src = set(), {}
        def can_g(g):
            if g is None or g[0] != "gather" or len(g[3]) != 1 or (len(g) > 4 and g[4]):
                return None
            s = g[3][0][0]
            if s not in D or s in alias or g[1] == s or self.size(s) > self.T:
                return None
            return s

        def reuse(start, s):
            for k in range(start, len(mir)):
                if k in skip:
                    return False
                mk = mir[k]
                if mk[0] in ("label", "jump", "jumpif") or s in _mir_defs(mk):
                    return False
                if mk[0] == "gather" and len(mk[3]) == 1 and mk[3][0][0] == s and not (len(mk) > 4 and mk[4]):
                    return True
            return False

        def ensure(src):
            nonlocal cur, held, nfill
            if cur != src:
                held = self._tmp(self.space[src])
                if src in self.ext:
                    self.ext[held] = self.ext[src]
                if base is not None:
                    self.phys[held] = base
                self.span_held.add(held)
                self.span_src[held] = src
                out.append(("blk", [("ld", 0, src)], [(0, held)]))
                cur, nfill = src, nfill + 1
            return held
        i = 0
        while i < len(mir):
            ins = mir[i]
            nxt = mir[i + 1] if i + 1 < len(mir) else None
            if i in skip:
                cur = None
                if ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and len(ins[2]) == 1 and \
                        nxt[1] == ins[2][0][1] and nxt[2] in self.base:
                    u = ins[1][-1]
                    if u[0] == "lds" and u[2] in D and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                        skipped["loop"] += 1
                elif ins[0] in ("seg", "blk"):
                    blks = ins[1] if ins[0] == "seg" else [ins]
                    for b in blks:
                        for u in b[1]:
                            if u[0] == "ldr" and u[4] is not None and u[2] is not None and u[2] in D and u[4] in self.base:
                                skipped["loop"] += 1
                out.append(ins)
                i += 1
                continue
            if ins[0] in ("label", "jump", "jumpif"):
                cur = None
            src = None
            if ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and len(ins[2]) == 1 and \
                    nxt[1] == ins[2][0][1] and nxt[2] in self.base:
                u = ins[1][-1]
                if u[0] == "lds" and u[2] in D and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                    why = "constant" if u[2] in alias else "parts" if any(x != u[2] for x, h in nxt[3]) \
                        else "self" if nxt[1] == u[2] else None
                    if why is None:
                        src = u[2]
                    else:
                        skipped[why] += 1
                elif has_amg and u[0] == "fill" and self.base[nxt[2]] is None and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                    s = can_g(nxt)
                    if s is not None and (cur == s or reuse(i + 2, s)):
                        h = ensure(s)
                        out.append(ins)
                        out.append(("gather", nxt[1], nxt[2], [(h, nxt[3][0][1])]))
                        npage += 1
                        i += 2
                        continue
            if src is not None:
                h = ensure(src)
                out.append(("blk", list(ins[1][:-1]) + [("lds", u[1], h, u[3])], ins[2]))
                out.append(("gather", nxt[1], nxt[2], [(h, hl) for _, hl in nxt[3]]))
                npage += 1
                i += 2
                continue
            if ins[0] in ("seg", "blk"):
                is_seg = ins[0] == "seg"
                blks = ins[1] if is_seg else [ins]
                sdefs = {r for b in blks for r in _mir_defs(b)}
                cands = Counter()
                for b in blks:
                    for u in b[1]:
                        if u[0] == "ldr" and u[4] is not None and u[2] is not None and u[2] in D:
                            s = u[2]
                            why = "constant" if s in alias else "parts" if any(x != s for x, _ in u[5]) \
                                else "self" if s in sdefs else "nobase" if u[4] not in self.base else None
                            if why is None:
                                cands[s] += 1
                            else:
                                skipped[why] += 1
                if cands:
                    pick = max(cands, key=lambda r: (cands[r], r == cur))
                    for r, cnt in cands.items():
                        if r != pick:
                            skipped["seg-multi"] += cnt
                    h = ensure(pick)
                    nblks = []
                    for b in blks:
                        nu = []
                        for u in b[1]:
                            if u[0] == "ldr" and u[4] is not None and u[2] == pick and \
                                    all(x == pick for x, _ in u[5]) and u[4] in self.base:
                                nu.append((u[0], u[1], h, u[3], u[4], [(h, hl) for _, hl in u[5]]))
                                npage += 1
                            elif u[0] == "ldr" and u[4] is not None and u[2] is None and \
                                    u[5] and all(x == pick for x, _ in u[5]):
                                nu.append((u[0], u[1], None, u[3], u[4], [(h, hl) for _, hl in u[5]]))
                                npage += 1
                            elif u[0] == "ld" and u[2] == pick:
                                nu.append((u[0], u[1], h))
                            elif u[0] == "lds" and u[2] == pick:
                                nu.append((u[0], u[1], h, u[3]))
                            else:
                                nu.append(u)
                        nblks.append(("blk", nu, b[2]))
                    ins = ("seg", nblks) if is_seg else nblks[0]
            if has_amg and ins[0] == "gather":
                s = can_g(ins)
                if s is not None and (cur == s or reuse(i + 1, s)):
                    h = ensure(s)
                    out.append(("gather", ins[1], ins[2], [(h, ins[3][0][1])]))
                    npage += 1
                    i += 1
                    continue
            if cur is not None and cur in _mir_defs(ins):
                cur = None
            out.append(ins)
            i += 1
        self.span_stat = (nfill, npage, dict(skipped))
        if base is not None:
            self._log("span: %d gathers read the L1 span at tile %d, %d fills (static), kept on today's path: %s" % (
                npage, base, nfill, ", ".join("%s %d" % kv for kv in sorted(skipped.items())) or "none"))
        return out

    def _span_fill_gbatch(self, mir, D, base, alias=None, skip=()):
        """Extended _span_fill for gbatch: also redirects pending DRAM halos to read the L1 span (kd=0 L1 halo
        instead of scalar 4-byte DRAM reads), serves pseg patched loads inside fused segs and unsplit/fill gathers
        from the span, and turns plain ldrs of the span-held source inside the same seg into L1 ld/lds.
        Composes with --span 3 (base is None, skip=loop regions) so colour 0 is shared with Krylov loops."""
        out, cur, held, nfill, npage, l1_halos, skipped = [], None, None, 0, 0, 0, Counter()
        alias = self.alias if alias is None else alias
        self.span_held, self.span_src = set(), {}
        pending_halo, h_to_src = {}, {}

        def drop_halo_for_src(s):
            if s in pending_halo:
                for _, h in pending_halo.pop(s):
                    h_to_src.pop(h, None)

        def drop_halo_used(ins):
            for r in _mir_uses(ins):
                if isinstance(r, tuple) and r[0] == "H" and r[1] in h_to_src:
                    s = h_to_src.pop(r[1])
                    if s in pending_halo:
                        pending_halo[s] = [(idx, h) for idx, h in pending_halo[s] if h != r[1]]
                        if not pending_halo[s]:
                            del pending_halo[s]

        def ensure_span(src):
            nonlocal cur, held, nfill, l1_halos
            if cur != src:
                held = self._tmp(self.space[src])
                if src in self.ext:
                    self.ext[held] = self.ext[src]
                if base is not None:
                    self.phys[held] = base
                self.span_held.add(held)
                self.span_src[held] = src
                out.append(("blk", [("ld", 0, src)], [(0, held)]))
                cur, nfill = src, nfill + 1
                if src in pending_halo:
                    for pidx, ph in pending_halo.pop(src):
                        h_to_src.pop(ph, None)
                        out[pidx] = None
                        out.append(("halo", ph, held))
                        l1_halos += 1

        i = 0
        while i < len(mir):
            ins = mir[i]
            nxt = mir[i + 1] if i + 1 < len(mir) else None
            if i in skip:
                cur = None
                pending_halo.clear()
                h_to_src.clear()
                if ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and len(ins[2]) == 1 and \
                        nxt[1] == ins[2][0][1] and nxt[2] in self.base:
                    u = ins[1][-1]
                    if u[0] == "lds" and u[2] in D and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                        skipped["loop"] += 1
                out.append(ins)
                i += 1
                continue
            if ins[0] in ("label", "jump", "jumpif"):
                cur = None
                pending_halo.clear()
                h_to_src.clear()
                out.append(ins)
                i += 1
                continue
            if ins[0] == "halo":
                h, s = ins[1], ins[2]
                if s in D and s not in alias:
                    if cur == s:
                        out.append(("halo", h, held))
                        l1_halos += 1
                    else:
                        pending_halo.setdefault(s, []).append((len(out), h))
                        h_to_src[h] = s
                        out.append(ins)
                    i += 1
                    continue
            if ins[0] == "seg" or (ins[0] == "blk" and any(u[0] == "ldr" and u[4] is not None for u in ins[1])):
                is_seg = ins[0] == "seg"
                blks = ins[1] if is_seg else [ins]
                seg_defs = set(_mir_defs(ins))
                cand = Counter()
                for b in blks:
                    if b[0] != "blk":
                        continue
                    for u in b[1]:
                        if u[0] == "ldr" and u[4] is not None:
                            srcs = {x for x, _ in u[5]} | ({u[2]} if u[2] is not None else set())
                            if len(srcs) == 1:
                                s0 = next(iter(srcs))
                                if s0 in D and s0 not in alias and s0 not in seg_defs:
                                    cand[s0] += 1
                if cand:
                    src = cur if cur in cand else cand.most_common(1)[0][0]
                    ensure_span(src)
                    new_blks = []
                    for b in blks:
                        if b[0] != "blk":
                            new_blks.append(b)
                            continue
                        nu = []
                        for u in b[1]:
                            if u[0] == "ldr" and u[4] is not None:
                                srcs = {x for x, _ in u[5]} | ({u[2]} if u[2] is not None else set())
                                if srcs == {src}:
                                    nu.append(("ldr", u[1], held if u[2] == src else None, u[3], u[4],
                                               [(held, h) for _, h in u[5]]))
                                    npage += 1
                                    continue
                            elif u[0] == "ldr" and u[4] is None and u[2] == src:
                                if u[3] == 0:
                                    nu.append(("ld", u[1], held))
                                    continue
                                if u[3] % 4 == 0:
                                    nu.append(("lds", u[1], held, u[3]))
                                    continue
                            elif u[0] == "ld" and u[2] == src:
                                nu.append(("ld", u[1], held))
                                continue
                            elif u[0] == "lds" and u[2] == src:
                                nu.append(("lds", u[1], held, u[3]))
                                continue
                            nu.append(u)
                        new_blks.append(("blk", nu, b[2]))
                    ins = ("seg", new_blks) if is_seg else new_blks[0]
                drop_halo_used(ins)
                for d in seg_defs:
                    if d == cur:
                        cur = None
                    drop_halo_for_src(d)
                out.append(ins)
                i += 1
                continue
            src, kind = None, None
            if ins[0] == "blk" and nxt is not None and nxt[0] == "gather" and len(ins[2]) == 1 and \
                    nxt[1] == ins[2][0][1] and nxt[2] in self.base:
                u = ins[1][-1]
                if u[0] == "lds" and u[2] in D and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                    why = "constant" if u[2] in alias else "parts" if any(x != u[2] for x, h in nxt[3]) \
                        else "self" if nxt[1] == u[2] else None
                    if why is None:
                        src, kind = u[2], "lds"
                    else:
                        skipped[why] += 1
                elif u[0] == "fill" and (len(ins[1]) == 1 or (len(ins[1]) == 2 and ins[1][0][2] == "__anchor__")):
                    srcs = {x for x, _ in nxt[3]}
                    if len(srcs) == 1:
                        s0 = next(iter(srcs))
                        if s0 in D and s0 not in alias and nxt[1] != s0 and (cur == s0 or s0 in pending_halo):
                            src, kind = s0, "fill"
            elif ins[0] == "blk" and len(ins[1]) == 1 and ins[1][0][0] == "ldr" and ins[1][0][4] is not None:
                u = ins[1][0]
                srcs = {x for x, _ in u[5]} | ({u[2]} if u[2] is not None else set())
                if len(srcs) == 1:
                    s0 = next(iter(srcs))
                    if s0 in D and s0 not in alias and s0 not in _mir_defs(ins):
                        src, kind = s0, "ldr_blk"
            elif ins[0] == "gather":
                srcs = {x for x, _ in ins[3]}
                if len(srcs) == 1:
                    s0 = next(iter(srcs))
                    if s0 in D and s0 not in alias and ins[1] != s0 and (cur == s0 or s0 in pending_halo):
                        src, kind = s0, "unsplit"
            if src is not None:
                ensure_span(src)
                if kind == "lds":
                    u = ins[1][-1]
                    out.append(("blk", list(ins[1][:-1]) + [("lds", u[1], held, u[3])], ins[2]))
                    out.append(("gather", nxt[1], nxt[2], [(held, h) for _, h in nxt[3]]))
                    npage += 1
                    i += 2
                    continue
                if kind == "fill":
                    out.append(ins)
                    out.append(("gather", nxt[1], nxt[2], [(held, h) for _, h in nxt[3]]))
                    npage += 1
                    i += 2
                    continue
                if kind == "ldr_blk":
                    u = ins[1][0]
                    out.append(("blk", [("ldr", u[1], held if u[2] == src else None, u[3], u[4],
                                         [(held, h) for _, h in u[5]])], ins[2]))
                    npage += 1
                    i += 1
                    continue
                out.append(("gather", ins[1], ins[2], [(held, h) for _, h in ins[3]]))
                npage += 1
                i += 1
                continue
            drop_halo_used(ins)
            for d in _mir_defs(ins):
                if d == cur:
                    cur = None
                drop_halo_for_src(d)
            out.append(ins)
            i += 1
        self.span_stat = (nfill, npage, dict(skipped))
        self.span_l1_halos = l1_halos
        if base is not None:
            self._log("span: %d gathers read the L1 span at tile %d, %d fills (static), %d L1 halos, kept on today's path: %s" % (
                npage, base, nfill, l1_halos, ", ".join("%s %d" % kv for kv in sorted(skipped.items())) or "none"))
        return [x for x in out if x is not None]

    def _overlay(self, regs, T, isv, l1_vec=0, first=()):
        """wplace 2: home a vector register (heaviest first) on consecutive L1 tiles across the one-tile pool [0, ns)
        and the l1_vec vector colours [ns, ns + l1_vec * T), so narrow multigrid vectors pack side-by-side inside a
        colour instead of consuming T tiles each or spilling to DRAM. Never beside a register that shares a tile loop
        with it (a block's or a fused run's), never on the anchor or the fold tiles. {register: first tile}."""
        phys, ns = self.phys, self.nsmall
        adj_b, reg_id = self._adj_bits, self._reg_id
        R = len(adj_b)
        end = ns + l1_vec * T
        if end <= 0:
            return {}
        first_s = set(first)
        ord_regs = [r for r in regs if r in first_s] + [r for r in regs if r not in first_s]
        ckey = (id(self._adj_bits), id(self._reg_id), len(self.mir))
        ccache = getattr(self, "_cocc_cache", None)
        if ccache is not None and ccache[0] == ckey:
            cocc_b = ccache[1]
        else:
            cocc_b = {}
            for ins in self.mir:
                op = ins[0]
                if op == "blk" or op == "seg":
                    rr = []
                    rm = 0
                    for b in ((ins,) if op == "blk" else ins[1]):
                        for r in _mir_uses(b) + _mir_defs(b):
                            if r != "__anchor__" and type(r) is not tuple:
                                ri = reg_id.get(r)
                                if ri is not None:
                                    rm |= 1 << ri
                                    rr.append(r)
                    for r in rr:
                        cocc_b[r] = cocc_b.get(r, 0) | rm
            self._cocc_cache = (ckey, cocc_b)
        FIXED_BIT = 1 << R
        tile_members = [0] * end
        for t in ({phys["__anchor__"]} | {phys[r] for r in self.fold if r in phys} | set(self.ztiles)):
            if 0 <= t < end:
                tile_members[t] |= FIXED_BIT
        for y, p in phys.items():
            if y != "__anchor__" and type(y) is not tuple and p < ns and not isv(y):
                yi = reg_id.get(y)
                if yi is not None:
                    tile_members[p] |= 1 << yi
        # precompute candidate lists per width n (at most T distinct values)
        cands_cache = {}
        def _cands(n):
            c = cands_cache.get(n)
            if c is None:
                if n == T:
                    c = list(range(max(0, ns - n + 1))) + [ns + k * T for k in range(l1_vec)]
                    if l1_vec:
                        c += list(range(max(0, ns - n + 1), min(ns, end - n + 1)))
                else:
                    c = list(range(max(0, ns - n + 1)))
                    if l1_vec:
                        c += list(range(end - n, ns - 1, -1))
                        c += list(range(max(0, ns - n + 1), min(ns, end - n + 1)))
                cands_cache[n] = c
            return c
        out = {}
        ext = self.ext
        space = self.space
        Ts = self.Ts
        wide = self.lay.wide
        for r in ord_regs:
            sz = (max(1, ext[r]) if r in ext else Ts[space[r].name]) if (type(r) is int and space[r].name in wide) else 1
            n = sz if sz < T else T
            ri = reg_id[r]
            near_b = adj_b[ri] | cocc_b.get(r, 0) | FIXED_BIT
            cands = (ns,) if (r in first_s and l1_vec) else _cands(n)
            found = None
            if n == 1:
                for o in cands:
                    if not (near_b & tile_members[o]):
                        found = o
                        break
            else:
                for o in cands:
                    ok = True
                    for t in range(o, o + n):
                        if near_b & tile_members[t]:
                            ok = False
                            break
                    if ok:
                        found = o
                        break
            if found is not None:
                out[r] = found
                bit_r = 1 << ri
                for t in range(found, found + n):
                    tile_members[t] |= bit_r
        return out

    # ---- narrow: an in-place constant every streamed read of which is an unpatched reader page at a lane shift % 8 == 0
    # (so the bf16 page keeps 16-B unpack alignment) gets a bf16 shadow in DRAM (constant index narrow_slot[r]) that its
    # reader pages stream: half their bytes. Compute widens it to fp32 in Dest (C_LDRH, exact). B_FETCH copies into L1
    # still read the fp32 pages. pre_h holds the bf16 (nearest even) values memu uses for the in-place reads; the fp32
    # program (emu.py, prog_pre) stays the reference the rounding is graded against.
    def _narrow(self):
        src = {t: self.fetched_from[t] for t in self.alias}
        why = defaultdict(set)   # excluded constant -> reasons
        for ins in self.mir:
            blks = [ins] if ins[0] == "blk" else [b for b in ins[1] if b[0] == "blk"] if ins[0] == "seg" else []
            for b in blks:
                for u in b[1]:
                    if u[0] != "ldr":
                        continue
                    for x, _ in u[5]:
                        if x in src:
                            why[src[x]].add("part")
                    if u[2] in src and u[4] is not None:
                        why[src[u[2]]].add("patched")
                    if u[2] in src and u[3] % 8:
                        why[src[u[2]]].add("shift")
            if ins[0] == "gather":
                for x, _ in ins[3]:
                    if x in src:
                        why[src[x]].add("gather")
        self.narrow = set(src.values()) - set(why)
        self.narrow_slot, self.cpages = {}, sum(self.size(r) for r in self.streamed)   # bf16 shadows after the fp32 ones
        for r in sorted(self.narrow):
            self.narrow_slot[r], self.cpages = self.cpages, self.cpages + self.size(r)
        self.cpages = _dram_stride(self.cpages)
        from .. import _native
        self.pre_h = {}
        for r in self.narrow:
            res = _native.bf16_bits_finite(self.pre[r])
            if res is not None:
                self.pre_h[r], nonfin = res
                assert not nonfin   # finite
            else:
                self.pre_h[r] = bf16_bits(self.pre[r])   # uint16 bits, not an fp32 copy of every narrowed constant
                assert not np.any((self.pre_h[r] & 0x7F80) == 0x7F80)   # finite
        cnt = Counter(k for r in set(why) & set(src.values()) for k in why[r])
        self._log(f"narrow: {len(self.narrow)} of {len(set(src.values()))} in-place constants bf16 in DRAM, excluded by "
                  + (", ".join(f"{k} {n}" for k, n in sorted(cnt.items())) or "nothing"))
        self.narrow_home = set()
        if self.narrow_on >= 2:
            self._narrow_homes()

    # ---- narrow 2: a DRAM-homed vector written only in the outer body and read inside a solve loop (the matrix
    # coefficients and preconditioner diagonals, never a field, a Krylov vector or a preloaded value), read only as
    # unpatched reader pages at a lane shift % 8 == 0 and stored only through the writer ring, is packed to bf16 (C_STWH)
    # and read back widened (C_LDRH): half its bytes both ways. memu rounds its stores the same way. narrow 3 drops the
    # read-in-a-solve condition (every outer temporary): on pitz_r4 that moved the U solve from 3 to 25 iterations,
    # because fluxes and face gradients cancel in the divergence sums and bf16 leaves their rounding as the result.
    def _narrow_homes(self):
        from .census import region_of
        reg = region_of(self.mir)
        cand = {r for r in self.dram if r not in self.alias}
        state = {self.ren(r) for _, c in self.prog.state for r in np.ravel(c)}
        why = defaultdict(set)
        for r in cand:
            if r in state:
                why[r].add("state")
            if r in self.pre:
                why[r].add("pre")
        insolve = set()
        for j, ins in enumerate(self.mir):
            if ins[0] in ("blk", "seg"):
                for b in ([ins] if ins[0] == "blk" else ins[1]):
                    if b[0] != "blk":
                        continue
                    for u in b[1]:
                        if u[0] == "ldr" and reg[j].startswith("solve"):
                            insolve.add(u[2])
                        if u[0] == "ldr":
                            for x, _ in u[5]:
                                if x in cand:
                                    why[x].add("part")
                            if u[2] in cand and (u[4] is not None or u[3] % 8):
                                why[u[2]].add("patched" if u[4] is not None else "shift")
                        elif u[0] in ("ld", "lds") and u[2] in cand:
                            why[u[2]].add("ld")
                    for _, r in b[2]:
                        if r in cand and reg[j].startswith("solve"):
                            why[r].add("solve")
            else:
                for r in set(_mir_uses(ins)) | set(_mir_defs(ins)):
                    if r in cand:
                        why[r].add(ins[0])
        if self.narrow_on == 2:
            for r in cand - insolve:
                why[r].add("notsolve")
        self.narrow_home = cand - set(why)
        if os.environ.get("CFD_NARROW_DEBUG"):
            st = Counter(reg[j] for j, ins in enumerate(self.mir))
            self._log(f"narrow 2 debug: regions {dict(st)}, state in dram {len(state & self.dram)}, cand {len(cand)}")
        cnt = Counter(k for r in why for k in why[r])
        self._log(f"narrow 2: {len(self.narrow_home)} of {len(cand)} DRAM-homed vectors bf16, excluded by "
                  + (", ".join(f"{k} {n}" for k, n in sorted(cnt.items())) or "nothing"))

    # ---- sync insertion (on physical tiles)
    def _dedup(self):
        """dedup: a fused run whose blocks read one DRAM page (same register, shift and patch) more than once streams
        it once: a copy block ahead of the first reader puts it in a one-tile scratch, every reader loads that.
        dedup=1 allocates new scratch tiles after the one-tile registers (shifting vector homes up).
        dedup=2 borrows dead L1 tiles (dead vector-colour tiles first, then dead one-tile slots) at +0 extra L1 bytes,
        recording vslots tile borrows in locmap so _sync inserts exact inter-agent barriers."""
        key = lambda u: (u[2], u[3], u[4], tuple(u[5]))
        if int(self.dedup) >= 2:
            ud, reg_list, reg_id, lin_b, lout_b = _liveness_bits(self.mir)
            phys, T = self.phys, self.T
            wr = {r for _, d in ud for r in d}
            vslot_of = {t: b0 for b0, n0 in self.vslots for t in range(b0, b0 + n0)}
            always_busy = {phys["__anchor__"]} | {phys[r] for r in self.fold if r in phys} | set(self.ztiles)
            state_regs = {self.ren(r) for _, c in self.prog.state for r in c.ravel()}
            pin = set(self.masks.values()) | set(self.live_entry) | state_regs | {r for r in self.pre if r not in wr}
            for r in pin:
                if r in phys and phys[r] < DBASE:
                    p = phys[r]
                    if self.is_vec(r):
                        always_busy.update(range(p, p + min(self.size(r), T)))
                    else:
                        always_busy.add(p)
            cand_tiles = list(range(self.nsmall, self.ntiles)) + list(range(self.nsmall))
            nruns, npages, nsaved, max_borrow = 0, 0, 0, 0
            for i, ins in enumerate(self.mir):
                if ins[0] != "seg":
                    continue
                blks = ins[1]
                uses = defaultdict(list)
                for j, b in enumerate(blks):
                    if b[0] == "blk":
                        for u in b[1]:
                            if u[0] == "ldr":
                                uses[key(u)].append(j)
                dup = {k: (v[0], v[-1], len(v) - 1) for k, v in uses.items() if len(v) > 1}
                if not dup:
                    continue
                busy = set(always_busy)
                m_live = lin_b[i] | lout_b[i]
                for r in ud[i][0]:
                    ri = reg_id.get(r)
                    if ri is not None:
                        m_live |= 1 << ri
                for r in ud[i][1]:
                    ri = reg_id.get(r)
                    if ri is not None:
                        m_live |= 1 << ri
                while m_live:
                    lsb = m_live & -m_live
                    r = reg_list[lsb.bit_length() - 1]
                    m_live ^= lsb
                    if type(r) is tuple or r not in phys:
                        continue
                    p = phys[r]
                    if p >= DBASE:
                        continue
                    if self.is_vec(r):
                        busy.update(range(p, p + min(self.size(r), T)))
                    else:
                        busy.add(p)
                free_tiles = [t for t in cand_tiles if t not in busy]
                if not free_tiles:
                    continue
                # Colour heaviest-saving dup intervals first up to len(free_tiles) concurrent colours (0 extra L1)
                col, ends = {}, []
                for k, (a, z, sav) in sorted(dup.items(), key=lambda kv: (-kv[1][2], kv[1][0], kv[1][1])):
                    c = next((c for c, ivs in enumerate(ends) if all(z < ia or a > iz for ia, iz in ivs)), None)
                    if c is None:
                        if len(ends) >= len(free_tiles):
                            continue
                        ends.append([(a, z)])
                        c = len(ends) - 1
                    else:
                        ends[c].append((a, z))
                    col[k] = free_tiles[c]
                if not col:
                    continue
                regs = {k: self._tmp(SCRATCH) for k in col}
                for k, r in regs.items():
                    t = col[k]
                    phys[r] = t
                    if t not in self.locmap and t in vslot_of:
                        self.locmap[t] = self.locmap.get(vslot_of[t], vslot_of[t])
                out = []
                for j, b in enumerate(blks):
                    for k, r in regs.items():
                        if dup[k][0] == j:
                            out.append(("blk", [("ldr", 0) + k[:3] + (k[3],)], [(0, r)]))
                    if b[0] == "blk":
                        b = ("blk", [("ld", u[1], regs[key(u)]) if u[0] == "ldr" and key(u) in regs else u
                                     for u in b[1]], b[2])
                    out.append(b)
                self.mir[i] = ("seg", out)
                nruns += 1
                npages += len(col)
                nsaved += sum(dup[k][2] for k in col)
                max_borrow = max(max_borrow, len(ends))
            self._log("dedup 2: %d runs, %d pages now streamed once, %d reads fewer per tile pass, 0 extra tiles (peak %d borrowed)" % (
                nruns, npages, nsaved, max_borrow))
            return
        segs, need, saved = [], 0, 0
        for i, ins in enumerate(self.mir):
            if ins[0] != "seg":
                continue
            blks = ins[1]
            uses = defaultdict(list)
            for j, b in enumerate(blks):
                if b[0] == "blk":
                    for u in b[1]:
                        if u[0] == "ldr":
                            uses[key(u)].append(j)
            dup = {k: (v[0], v[-1]) for k, v in uses.items() if len(v) > 1}
            saved += sum(len(v) - 1 for v in uses.values())
            if not dup:
                continue
            col, ends = {}, []     # interval colouring over block positions: copy block at first, last reader at end
            for k, (a, z) in sorted(dup.items(), key=lambda kv: kv[1]):
                c = next((c for c, e in enumerate(ends) if e < a), None)
                if c is None:
                    ends.append(z)
                    c = len(ends) - 1
                ends[c] = z
                col[k] = c
            need = max(need, len(ends))
            segs.append((i, dup, col))
        if not segs:
            return
        base, K, T = self.nsmall, need, self.T
        for r, p in self.phys.items():
            if base <= p < DBASE:
                self.phys[r] = p + K
        self.vslots = [(b + K, n) for b, n in self.vslots]
        if self.ovl:
            self.ovl = {r: v + K for r, v in self.ovl.items()}
            self.ovdev = {v + K: o for v, o in self.ovdev.items()}
            self.ovwid = {v + K: w for v, w in self.ovwid.items()}
        self.nsmall += K
        self.ntiles += K
        for i, dup, col in segs:
            regs = {k: self._tmp(SCRATCH) for k in dup}
            for k, r in regs.items():
                self.phys[r] = base + col[k]
            out = []
            for j, b in enumerate(self.mir[i][1]):
                for k, (a, _) in dup.items():
                    if a == j:
                        out.append(("blk", [("ldr", 0) + k[:3] + (k[3],)], [(0, regs[k])]))
                if b[0] == "blk":
                    b = ("blk", [("ld", u[1], regs[key(u)]) if u[0] == "ldr" and key(u) in regs else u
                                 for u in b[1]], b[2])
                out.append(b)
            self.mir[i] = ("seg", out)
        self._log("dedup: %d runs, %d pages now streamed once, %d reads fewer per tile pass, %d scratch tiles" % (
            len(segs), sum(len(d) for _, d, _ in segs), saved, K))

    def _gather_split(self):
        """gsplit: in a stretch of gathers (each with its shifted-load block), every gather patches its local residue
        and zeros in place (mode 1) and its halo values after the stretch's last gather (mode 2), so NCRISC does all
        local work before it waits for any neighbour's halo."""
        def lds_blk(x):
            return x[0] == "blk" and all(u[0] in ("lds", "fill") or (u[0] == "ld" and u[2] == "__anchor__") for u in x[1])

        def remote(x):
            return any(h is not None for _, h in x[3]) and len(x) == 4
        out, i, mir = [], 0, self.mir
        while i < len(mir):
            j = i
            while j < len(mir) and (lds_blk(mir[j]) or mir[j][0] in ("gather", "tok")):
                j += 1
            win = mir[i:j] if j > i else [mir[i]]
            if sum(1 for x in win if x[0] == "gather" and remote(x)) >= 2:
                tail, ng = [], 0
                for x in win:
                    if x[0] == "gather" and remote(x):
                        # bloc K: BRISC patches the local part of every K-th one (mode 4), NCRISC its halo values
                        onb = self.bloc and ng % self.bloc == 0 and self.phys[x[1]] < DBASE and \
                            all(self.phys[s] < DBASE for s, _ in x[3])
                        ng += 1
                        out.append(x + (4 if onb else 1,))
                        tail.append(x + (2,))
                    else:
                        out.append(x)
                out += tail
            else:
                out += win
            i = max(j, i + 1)
        self.mir = out

    S_OPS = ("add", "sub", "mul", "div", "max", "min", "where", "mad", "msb")
    S_UN = ("neg", "abs", "gtz", "gez", "ltz", "lez", "eqz", "nez")

    def _b_scalars(self):
        """bscal: a block of one-tile (scalar) registers runs on BRISC on lane 0 in soft-float instead of as whole-tile
        SFPU passes on the reduction's latency path (a broadcast it reads becomes a lane-0 load). BRISC writes lane 0
        only, so each output some compute block, gather or halo reads as a whole tile is broadcast right after it by a
        compute block of rvf's (alpha and beta of a Krylov step; the exit flag and carried scalars need none)."""
        phys = self.phys
        # True SCALAR registers only: narrow patch vectors also have not is_vec(r) (1 tile),
        # but carry distinct per-face values across lanes and must not run lane-0-only on BRISC.
        small = lambda r: isinstance(r, int) and self.space[r] is SCALAR and phys[r] < DBASE

        def ok(x):
            if x[0] != "blk" or not x[2] or not all(small(r) for _, r in x[2]):
                return False
            for u in x[1]:
                if u[0] not in ("ld", "fill", "rvf", "cpd", "un", "op"):
                    return False
                if u[0] in ("ld", "rvf") and not (u[2] != "__anchor__" and small(u[2])):
                    return False
                if (u[0] == "op" and u[1] not in self.S_OPS) or (u[0] == "un" and u[1] not in self.S_UN):
                    return False
            return True
        cand = {i for i, x in enumerate(self.mir) if ok(x)}

        def tile_reads(x):
            if x[0] == "seg":
                return {r for b in x[1] for r in tile_reads(b)}
            if x[0] == "blk":
                return {u[2] for u in x[1] if u[0] in ("ld", "lds") and u[2] != "__anchor__"} | \
                       {r for u in x[1] if u[0] == "ldr" for r in ([u[2]] if u[2] is not None else []) + [s for s, _ in u[5]]}
            if x[0] == "gather":
                return {s for s, _ in x[3]}
            if x[0] == "halo":
                return {x[2]}
            return set()
        # lane-uniform registers (every lane holds the value): fill, rvf and per-lane math on uniform inputs. BRISC
        # computes lane 0 only, so a block whose output is read as a whole tile must produce a uniform value there.
        nonu = set()

        def blk_nonu(b):
            slot = {}
            for u in b[1]:
                k = u[0]
                if k in ("fill", "rvf"):
                    slot[u[1]] = True
                elif k == "ld":
                    slot[u[1]] = u[2] != "__anchor__" and u[2] not in nonu and small(u[2])
                elif k in ("lds", "ldr", "fold"):
                    slot[u[1]] = False
                elif k == "cpd":
                    slot[u[2]] = slot.get(u[1], False)
                elif k == "un":
                    slot[u[2]] = slot.get(u[2], False)
                elif k == "op":
                    slot[u[2]] = all(slot.get(s, False) for s in u[3:] if isinstance(s, int))
            return {r for s, r in b[2] if not slot.get(s, False)}
        while True:
            n0 = len(nonu)
            for x in self.mir:
                if x[0] == "blk":
                    nonu |= blk_nonu(x)
                elif x[0] == "seg":
                    for b in x[1]:
                        nonu |= blk_nonu(b)
                elif x[0] in ("red", "red2"):
                    nonu |= {fr for fr, _ in red_pairs(x)[0]}
                elif x[0] in ("gather", "fetch"):
                    nonu.add(x[1])
            if len(nonu) == n0:
                break
        nwork = {i: sum(u[0] in ("op", "un", "cpd") for u in self.mir[i][1]) for i in cand}
        conv = set(cand)
        while True:  # a block left on compute reads whole tiles too, so iterate to a fixed point
            reads = set()
            for i, x in enumerate(self.mir):
                if i not in conv:
                    reads |= tile_reads(x)
            # a broadcast back costs about what the SFPU pass it saves does
            keep = {i for i in conv if nwork[i] > sum(r in reads for _, r in self.mir[i][2])
                    and not any(r in reads and r in nonu for _, r in self.mir[i][2])}
            if keep == conv:
                break
            conv = keep
        out, nbc = [], 0
        for i, x in enumerate(self.mir):
            if i not in conv:
                out.append(x)
                continue
            out.append(("bscal", [("ld",) + u[1:3] if u[0] == "rvf" else u for u in x[1]], x[2]))
            bc = [(k, r) for k, r in enumerate(r_ for _, r_ in x[2] if r_ in reads)]
            if bc:
                out.append(("blk", [("rvf", k, r) for k, r in bc], bc))
                nbc += len(bc)
        self._log("bscal: %d scalar blocks on BRISC, %d broadcasts back" % (len(conv), nbc))
        self.mir = out

    def _b_gathers(self):
        """bgather: a gather with no halo entries whose sources and destination are L1 tiles runs on BRISC (mode 3),
        which otherwise waits; NCRISC keeps the halo-reading ones."""
        out, nb = [], 0
        for x in self.mir:
            if x[0] == "gather" and len(x) == 4 and self.phys[x[1]] < DBASE and \
                    all(self.phys[s] < DBASE and h is None for s, h in x[3]) and \
                    not (self.maps.tab[x[2]]["kind"] == 1).any():
                x = x + (3,)
                nb += 1
            out.append(x)
        self._log("bgather: %d gathers on BRISC" % nb)
        self.mir = out

    def _sync(self):
        from collections import deque
        mir = self.mir
        phys = self.phys
        shared = set()
        acc = []
        lm = getattr(self, "locmap", {})
        loc_id = {}
        for ins in mir:
            a = _mir_access(ins, phys)
            if lm:
                a = [(ag, lm.get(loc, loc), k) for ag, loc, k in a]
            if self.hsplit and ins[0] == "halo":
                a.append(("N", phys[ins[2]], "R"))
            acc.append(a)
            for ag, loc, k in a:
                if ag in "BN":
                    shared.add(loc)
                if loc not in loc_id:
                    loc_id[loc] = 1 << len(loc_id)
        # 7 sync channels x 3 kinds (R=0, W=1, Q=2) = 21 integer bitmasks of location bits
        _CH_SYNC = (("P", "U"), ("C", "B"), ("C", "N"), ("B", "C"), ("N", "C"), ("B", "N"), ("N", "B"))
        _CHK_CH = {"U": (0, 3, 4), "P": (3, 4), "B": (1, 6), "N": (2, 5)}
        _K_OFF = {"R": 0, "W": 1, "Q": 2}
        # Pre-encode acc[i] as (chk_chs, k_idx, bit, add_chs)
        acc_enc = []
        for a in acc:
            row = []
            for ag, loc, k in a:
                bit = loc_id[loc]
                ko = _K_OFF[k]
                in_sh = loc in shared
                if ag == "U":
                    add_c = (1, 2) if in_sh else ()
                elif ag == "P":
                    add_c = (0, 1, 2) if in_sh else (0,)
                elif ag == "B":
                    add_c = (3, 5)
                else:
                    add_c = (4, 6)
                row.append((_CHK_CH[ag], ko, bit, add_c))
            acc_enc.append(row)
        n = len(mir)
        succ = _mir_succ(mir)
        pred = [[] for _ in range(n)]
        for i, ss in enumerate(succ):
            for s in ss:
                pred[s].append(i)
        need_mask = [0] * n
        state_out = [None] * n
        work = deque(range(n))
        inq = [True] * n
        while work:
            i = work.popleft()
            inq[i] = False
            cur = [0] * 21
            for p in pred[i]:
                po = state_out[p]
                if po is not None:
                    for idx in range(21):
                        cur[idx] |= po[idx]
            nm = need_mask[i]
            if nm:
                for c in range(7):
                    if (nm >> c) & 1:
                        b = c * 3
                        cur[b] = cur[b + 1] = cur[b + 2] = 0
            for chk_chs, ko, bit, _ in acc_enc[i]:
                for c in chk_chs:
                    b = c * 3
                    if ko == 0:
                        hit = (cur[b + 1] | cur[b + 2]) & bit
                    elif ko == 1:
                        hit = (cur[b] | cur[b + 1] | cur[b + 2]) & bit
                    else:
                        hit = (cur[b] | cur[b + 1]) & bit
                    if hit:
                        nm |= 1 << c
                        cur[b] = cur[b + 1] = cur[b + 2] = 0
            need_mask[i] = nm
            for _, ko, bit, add_c in acc_enc[i]:
                for c in add_c:
                    cur[c * 3 + ko] |= bit
            cur_t = tuple(cur)
            if cur_t != state_out[i]:
                state_out[i] = cur_t
                for s in succ[i]:
                    if not inq[s]:
                        work.append(s)
                        inq[s] = True
        need = [{_CH_SYNC[c] for c in range(7) if (need_mask[i] >> c) & 1} for i in range(n)]
        if os.environ.get("CFD_SYNC_ALL") == "1":    # debugging: every agent pair synced before every MIR op
            every = {("C", "B"), ("C", "N"), ("B", "C"), ("N", "C"), ("B", "N"), ("N", "B"), ("P", "U")}
            need = [every if ins[0] in ("blk", "seg", "gather", "halo", "red", "out", "fetch") else need[i]
                    for i, ins in enumerate(mir)]
        out = []
        for i, ins in enumerate(mir):
            for s in sorted(need[i]):
                out.append(("tok",) if s == ("P", "U") else ("sync",) + s)
            out.append(self._seg_toks(ins) if ins[0] == "seg" else ins)
        self.mir = out

    def _seg_toks(self, ins):
        """Inside a fused run, a block that unpacks an L1 tile an earlier block of the same pass packed waits for a
        pack token; a tile read at or before the block that writes it is carried to the next pass (a partial), which
        a token at the end of the pass covers."""
        phys = self.phys
        rd = lambda b: {phys[u[2]] for u in b[1] if u[0] in ("ld", "lds", "rvf") and phys[u[2]] < DBASE}
        wr = lambda b: {phys[r] for _, r in b[2] if phys[r] < DBASE}
        items, packed, seen_rd, carried = [], set(), set(), False
        for b in ins[1]:
            r = rd(b)
            if r & packed:
                items.append(("tok",))
                packed.clear()
            seen_rd |= r
            carried |= bool(wr(b) & seen_rd)
            packed |= wr(b)
            items.append(b)
        if carried:
            items.append(("tok",))
        return ("seg", items)

    def summary(self):
        c = Counter(i[0] for i in self.mir)
        nb = [len(i[1]) for i in self.mir if i[0] == "blk"]
        # one-tile registers that hold a tile from the program's first instruction to its last: carried state and
        # preloaded constants. Each is 4096 B of every core's L1 that nothing else can use
        held = sum(1 for r in set(self.pre) | set(self.live_entry) if isinstance(r, int) and r in self.phys
                   and not (self.T > 1 and self.is_vec(r)))
        return (f"MIR {len(self.mir)}: {dict(c)}; uops/block {np.mean(nb):.1f}; tiles {self.ntiles} ({self.nsmall} "
                f"one-tile + {self.nvec} vectors, {self.ntiles - self.nsmall} tiles), DRAM vectors {self.ndram} + {len(self.alias)} in-place consts, "
                f"ldr {sum(u[0] == 'ldr' for i in self.mir if i[0] == 'blk' for u in i[1])}, halo slots "
                f"{self.nhalo} x {self.maps.hmax} ({self.hwords} words, {self.hwords_plan} unaliased; plan hmax {self.maps.hmax_q}); maps {len(self.maps.maps)}; peak fine halos live {self.halo_peak[0]} at MIR {self.halo_peak[1]} (defined at {self.halo_peak[2]}, phase index {self.halo_peak[3]}); P {self.P}, cells/core "
                f"{self.lay.count[self.prog.cells.name].max()}; peak halo readers (sent at, source, gathers at, allocation-time MIR) "
                f"{[(d, self.space[s].name, rd) for d, s, rd in getattr(self, 'halo_peak_readers', [])]}; "
                f"held from entry {held} one-tile, {self.beside_setup} beside the multigrid setup")


# ---- MIR helpers
def _mir_uses(ins):
    op = ins[0]
    if op == "blk":
        out = []
        append = out.append
        for u in ins[1]:
            u0 = u[0]
            if u0 == "ld" or u0 == "rvf" or u0 == "lds":
                append(u[2])
            elif u0 == "ldr":
                if u[2] is not None:
                    append(u[2])
                for s, h in u[5]:
                    append(s)
                    if h is not None:
                        append(("H", h))
        return out
    if op == "seg":       # the values the run reads before writing them
        out, d = [], set()
        for x in ins[1]:
            for r in _mir_uses(x):
                if r not in d:
                    out.append(r)
            d.update(_mir_defs(x))
        return out
    if op == "range":
        return _mir_uses(ins[3])
    if op == "gather":
        out = [s for s, _ in ins[3]]
        for _, h in ins[3]:
            if h is not None:
                out.append(("H", h))
        return out
    if op == "halo":
        return [ins[2]]
    if op == "red":
        return [ins[2]]
    if op == "red2":
        return [p for _, p in red_pairs(ins)[0]]
    if op == "out":
        return [ins[2]]
    if op == "jumpif":
        return [ins[1]]
    if op == "keep":
        return list(ins[1])
    return []


def _red(folds, parts, scope):
    """One cross-core reduction of 1..3 sums: ("red", fold, part[, scope]) or ("red2", fold, part, ..[, scope]);
    a trailing int is the mesh scope (vm_brisc B_RED: 1 this chip's partials, 2 the K chip sums)."""
    if len(folds) == 1:
        return ("red", folds[0], parts[0]) + ((scope,) if scope else ())
    return ("red2",) + tuple(x for f, p in zip(folds, parts) for x in (f, p)) + ((scope,) if scope else ())


def red_pairs(ins):
    """(fold, part) pairs and mesh scope of a "red" / "red2" MIR op."""
    if ins[0] == "red":
        return [(ins[1], ins[2])], (ins[3] if len(ins) > 3 else 0)
    n = (len(ins) - 1) // 2
    return list(zip(ins[1:2 * n:2], ins[2:2 * n + 1:2])), (ins[-1] if len(ins) % 2 == 0 else 0)


def _mir_defs(ins):
    op = ins[0]
    if op == "range":
        return _mir_defs(ins[3])
    if op == "seg":
        return [r for x in ins[1] for r in _mir_defs(x)]
    if op == "blk":
        return [r for _, r in ins[2]]
    if op == "gather":
        return [ins[1]]
    if op == "halo":
        return [("H", ins[1])]
    if op == "red":
        return [ins[1]]
    if op == "red2":
        return [f for f, _ in red_pairs(ins)[0]]
    if op == "fetch":
        return [ins[1]]
    return []


def _rename_uses(ins, ren):
    f = lambda r: ren.get(r, r)
    op = ins[0]
    if op == "blk":
        return ("blk", [(u[0], u[1], f(u[2])) + u[3:] if u[0] in ("ld", "rvf", "lds") else
                        (u[:2] + (f(u[2]) if u[2] is not None else None,) + u[3:5] + ([(f(s), h) for s, h in u[5]],))
                        if u[0] == "ldr" else u for u in ins[1]], ins[2])
    if op == "gather":
        return ("gather", f(ins[1]), ins[2], [(f(s), h) for s, h in ins[3]])
    if op == "red" and len(ins) > 4:
        return (op, ins[1], f(ins[2]), ins[3], ins[4], f(ins[5]))
    if op in ("red", "out"):
        return (op, ins[1], f(ins[2])) + tuple(ins[3:])
    if op == "red2":
        pairs, scope = red_pairs(ins)
        return _red([fr for fr, _ in pairs], [f(p) for _, p in pairs], scope)
    if op == "keep":
        return ("keep", [f(r) for r in ins[1]])
    return ins


def _rename_regs(ins, ren):
    """ins with the registers of ren replaced as plain block loads and as block results (the members of a run too)."""
    if ins[0] == "seg":
        return ("seg", [_rename_regs(x, ren) for x in ins[1]])
    if ins[0] != "blk":
        return ins
    f = lambda r: ren.get(r, r)
    return ("blk", [(u[0], u[1], f(u[2])) + tuple(u[3:]) if u[0] == "ld" else u for u in ins[1]], [(k, f(r)) for k, r in ins[2]])


def _adjacent_reduces(code, window=64):
    """Trace-level half of the pairing: reduce A ... reduce B with only ew/copy between and B not depending on A
    becomes (the between that does not need A) A B (the between that does). Lowering then puts nothing but B's partial
    between the two reds, so fusion cannot glue A's scalar consumers to B's operand, and joint_red groups them."""
    out, i = [], 0
    while i < len(code):
        a = code[i]
        if a[0] != "reduce":
            out.append(a)
            i += 1
            continue
        dep, rd, wr, dins, ind, hit = {a[1]}, {a[3]}, set(), [], [], None
        k = i + 1
        while k < len(code) and k <= i + window:
            b = code[k]
            u, d = _uses_defs(b)
            u, d = set(u), set(d)
            if b[0] == "reduce":
                if not u & dep and not d & (rd | wr | dep):
                    hit = b
                break
            if b[0] not in ("ew", "copy", "imm"):
                break
            if u & dep:
                dins.append(b)
                dep |= d
                wr |= d
                rd |= u
            elif d & (rd | wr | dep):
                break
            else:
                ind.append(b)
                wr |= d
            k += 1
        if hit is None or (not dins and not ind):
            out.append(a)
            i += 1
            continue
        out += ind + [a, hit] + dins
        i = k + 1
    return out


def _liveness_bits(mir):
    """Per MIR instruction: (uses, defs), register table (reg_list, reg_id), and integer bitmasks (live_in, live_out).
    Excludes '__anchor__' from the bitmask registers."""
    n = len(mir)
    succ = _mir_succ(mir)
    ud = [(_mir_uses(i), _mir_defs(i)) for i in mir]
    reg_id = {}
    reg_list = []
    um = [0] * n
    dm = [0] * n
    for i, (u, d) in enumerate(ud):
        mu = 0
        for r in u:
            if r == "__anchor__":
                continue
            ri = reg_id.get(r)
            if ri is None:
                ri = len(reg_list)
                reg_id[r] = ri
                reg_list.append(r)
            mu |= 1 << ri
        md = 0
        for r in d:
            if r == "__anchor__":
                continue
            ri = reg_id.get(r)
            if ri is None:
                ri = len(reg_list)
                reg_id[r] = ri
                reg_list.append(r)
            md |= 1 << ri
        um[i] = mu
        dm[i] = md
    lin = [0] * n
    lout = [0] * n
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            sc = succ[i]
            if len(sc) == 1:
                o = lin[sc[0]]
            elif not sc:
                o = 0
            else:
                o = 0
                for s in sc:
                    o |= lin[s]
            inn = (o & ~dm[i]) | um[i]
            if o != lout[i] or inn != lin[i]:
                lout[i] = o
                lin[i] = inn
                changed = True
    return ud, reg_list, reg_id, lin, lout


def _liveness(mir):
    """Per MIR instruction: (uses, defs), the registers live into it and the registers live out of it."""
    ud, reg_list, _, lin, lout = _liveness_bits(mir)
    def _decode(m):
        out = set()
        while m:
            lsb = m & -m
            out.add(reg_list[lsb.bit_length() - 1])
            m ^= lsb
        return out
    return ud, [_decode(m) for m in lin], [_decode(m) for m in lout]


def _mir_succ(mir):
    labels = {ins[1]: i for i, ins in enumerate(mir) if ins[0] == "label"}
    out = []
    for i, ins in enumerate(mir):
        nxt = [i + 1] if i + 1 < len(mir) else []
        if ins[0] == "jump":
            out.append([labels[ins[1]]])
        elif ins[0] == "jumpif":
            out.append(nxt + [labels[ins[2]]])
        else:
            out.append(nxt)
    return out


def _mir_access(ins, phys):
    """[(agent, physical tile, 'R'/'W')]; agents U P (compute unpack / pack), B, N. A DRAM-homed vector is read by
    the reader (N) and written by the writer (B)."""
    op = ins[0]
    a = []
    if op == "seg":
        return [x for b in ins[1] for x in _mir_access(b, phys)]
    if op == "blk":
        for u in ins[1]:
            if u[0] in ("ld", "rvf", "lds"):
                a.append(("U", phys[u[2]], "R"))
            elif u[0] == "ldr":
                for r in ([u[2]] if u[2] is not None else []) + [s for s, h in u[5]]:
                    a.append(("N", phys[r], "R"))
        for _, r in ins[2]:
            a.append(("B" if phys[r] >= DBASE else "P", phys[r], "W"))
    elif op == "gather":
        mode = ins[4] if len(ins) > 4 else 0
        ag = "B" if mode in (3, 4) else "N"     # bgather (3) and bloc (4) run on BRISC
        for s, h in ins[3]:
            a.append((ag, phys[s], "R"))
        # a split gather's parts patch disjoint lanes: "Q" orders against every access but another patch
        a.append((ag, phys[ins[1]], "Q" if mode in (1, 2, 4) else "W"))
    elif op == "bscal":
        a += [("B", phys[u[2]], "R") for u in ins[1] if u[0] == "ld"] + [("B", phys[r], "W") for _, r in ins[2]]
    elif op == "halo":
        a.append(("B", phys[ins[2]], "R"))
    elif op == "red":
        a.append(("B", phys[ins[2]], "R"))
        a.append(("B", phys[ins[1]], "W"))
    elif op == "red2":
        a += [("B", phys[p], "R") for _, p in red_pairs(ins)[0]] + [("B", phys[f], "W") for f, _ in red_pairs(ins)[0]]
    elif op == "out":
        a.append(("B", phys[ins[2]], "R"))
    elif op == "fetch":
        a.append(("B", phys[ins[1]], "W"))
    elif op == "jumpif":
        for ag in "UBN":
            a.append((ag, phys[ins[1]], "R"))
    return a


def _apply_sync(st, s):
    """Remove the facts a sync resolves. s = (X, Y): 'C' as X covers U and P facts, as Y it covers both too."""
    X, Y = s
    xs = ("U", "P") if X == "C" else (X,)
    ys = ("U", "P") if Y == "C" else (Y,)
    if s == ("P", "U"):
        xs, ys = ("P",), ("U",)
    return {f for f in st if not (f[1] in xs and f[3] in ys)}


def _needed(st, ag, loc, k, shared):
    out = set()
    for (l, x, kx, y) in st:
        if l != loc or y != ag or x == ag:
            continue
        if k not in "WQ" and kx not in "WQ" or k == kx == "Q":
            continue
        if x == "U" and ag == "P":
            continue          # PACK always follows UNPACK
        if x == "P" and ag == "U":
            out.add(("P", "U"))
        elif x in "UP" and ag in "BN":
            out.add(("C", ag))
        elif x in "BN" and ag in "UP":
            out.add((x, "C"))
        else:
            out.add((x, ag))
    return out

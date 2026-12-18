"""The resident program of a case: the solver's state as device registers, one traced SIMPLE iteration, and the outer
loop with simpleFoam's residualControl test, so the device runs the case to convergence on its own.

    prog = build(SimpleFoam(case, backend="ell", dtype=np.float32), max_outer=2000)

Construction (mesh, wall distance, initial fields, the first flux) stays on the host: it runs once.
"""
import numpy as np

from ttfluid.solver.mesh import NO_BC
from ttfluid.solver.ops import EllOps

from . import krylov
from .analysis import uses_defs
from .trace import SCALAR, Space, T, Tracer, _obj


def host_any(a, cells=None):
    """a.any() for a host array over the cells (or over the cells `cells`): the SPMD lowering (lower/spmd.py)
    replaces it to decide over the whole mesh."""
    return bool(np.any(a))


class TracedOps(EllOps):
    """EllOps over traced arrays: same constants, traced Krylov solves, boundary slots as gathers."""

    reported = staticmethod(lambda: True)  # build(): is the solve being traced one the history row reports?

    def __init__(self, ops, tr, pspace):
        self.__dict__.update(ops.__dict__)
        self.tr, self.pspace = tr, pspace
        self.perfs, self._bsl = [], {}     # _bsl: each patch's (cells, slots, positions) for bslots
        # Mark already-materialized read-only ELL arrays non-writeable so Tracer._lift_cache hits across ops/views.
        # Inspect e.__dict__ directly so lazy properties (dself, dother, delta) are never forced.
        ed = self.e.__dict__
        for attr in ("Sf", "magSf", "dc", "V", "internal", "boundary", "mask", "wown", "side"):
            arr = ed.get(attr)
            if type(arr) is np.ndarray and arr.flags.writeable:
                arr.flags.writeable = False
        if type(self.V) is np.ndarray and self.V.flags.writeable:
            self.V.flags.writeable = False

    def ddt(self, field, rDeltaT, old, c=1.0):
        if isinstance(rDeltaT, T):
            return self._ddt_traced_step(field, rDeltaT, old, c)
        if not isinstance(c, T):
            return super().ddt(field, rDeltaT, old, c)
        # backward's coefficient is a traced scalar (it changes after the first step), and a scalar cannot give a
        # host array its space: the volumes go in as a constant over the cells first
        sp = field.internal.space
        if isinstance(rDeltaT, T):         # localEuler: 1 / deltaT is a traced cell field itself
            V = rDeltaT * self.V
        else:
            V = T(self.tr, sp, np.array(self.tr.const(np.asarray(rDeltaT * self.V, self.tr.dtype), sp), object))
        M = super().ddt(field, rDeltaT, old, 0.0)
        M.diag = M.diag + c * V
        return M

    def _ddt_traced_step(self, field, rDeltaT, old, c):
        """adjustTimeStep: 1 / deltaT is a traced scalar too, so the volumes are a constant over the cells and both
        the diagonal and the source are built from it."""
        from ttfluid.solver.ops import EllMatrix, _b
        sp = field.internal.space
        rV = rDeltaT * T(self.tr, sp, np.array(self.tr.const(np.asarray(self.V, self.tr.dtype), sp), object))
        M = EllMatrix(self, field)
        M.diag = M.diag + c * rV
        M.source = M.source + _b(rV, old) * old
        return M

    # slot folds: the k-th step of a fold over ELL slots is tagged slotfold[result] = k, so the Machine can run slot k
    # only over the cells that have a k-th face (a lane prefix of each core under --sliced), the rest being padding,
    # which every fold here already treats as neutral (0 to a sum, the init or the cell's own value to a min / max)
    def _fold(self, f, out, s, j0):
        for j in range(j0, s.shape[1]):
            out = f(out, s[:, j])
            if isinstance(out, T) and out.space is self.pspace["__cells__"]:
                for r in out.c.ravel():
                    self.tr.slotfold[r] = j
        return out

    def rowsum(self, s):
        return self._fold(np.add, s[:, 0].copy(), s, 1) if isinstance(s, T) else super().rowsum(s)

    def rowdot(self, a, b):
        # each slot's product folded as it forms, so no slot-wide product vector is stored and re-read
        if not isinstance(b, T):
            return super().rowdot(a, b)
        out = a[:, 0] * b[:, 0]
        for j in range(1, b.shape[1]):
            out = out + a[:, j] * b[:, j]
            if out.space is self.pspace["__cells__"]:
                for r in out.c.ravel():
                    self.tr.slotfold[r] = j
        return out

    def rowmax(self, s, init):
        return self._fold(np.maximum, init, s, 0) if isinstance(s, T) else super().rowmax(s, init)

    def rowmin(self, s, init):
        return self._fold(np.minimum, init, s, 0) if isinstance(s, T) else super().rowmin(s, init)

    def krylov(self, symmetric, elliptic=False):
        levels = getattr(self, "amg_levels", None)              # an empty SALevels (--amg-depth 0) is falsy
        if symmetric:
            kind, f = "pcg", krylov.pcg
            if levels is not None:
                f = lambda A, x, b, c: krylov.amg_pcg(A, x, b, c, levels)
        elif elliptic and levels is not None:                   # a transonic pressure equation
            kind, f = "pbicgstab", lambda A, x, b, c: krylov.pbicgstab(A, x, b, c, krylov.cycle(A, levels).vcycle)
        elif krylov.TSOLVE == "jacobi":
            kind, f = "jacobi", lambda A, x, b, c: krylov.smooth_jacobi_multi([A], [x], [b], c)[0]
        elif krylov.TSOLVE == "rbgs":
            kind, f = "rbgs", lambda A, x, b, c: krylov.smooth_rbgs1([A], [x], [b], c, getattr(self, "rb_plan", None))[0]
        elif krylov.TSOLVE == "mr":
            kind, f = "mr", lambda A, x, b, c: krylov.mr_multi([A], [x], [b], c)[0]
        else:
            kind, f = "pbicgstab", krylov.pbicgstab

        def run(A, x, b, c):
            perf = f(A, x, b, c)
            if self.reported():
                self.perfs.append((kind, perf))
            return perf
        return run

    @property
    def krylov_multi(self):
        mode = krylov.USOLVE
        if mode == "bicgstab":
            return None
        if mode == "bicgstab3":
            fn = lambda As, xs, bs, c: krylov.pbicgstab_multi(As, xs, bs, c, split_x=False)
        elif mode == "bicgstab3s":
            fn = lambda As, xs, bs, c: krylov.pbicgstab_multi(As, xs, bs, c, split_x=True)
        elif mode == "jacobi1":
            fn = krylov.smooth_jacobi1
        elif mode == "jacobi3":
            fn = krylov.smooth_jacobi_multi
        elif mode == "rbgs1":
            fn = lambda As, xs, bs, c: krylov.smooth_rbgs1(As, xs, bs, c, getattr(self, "rb_plan", None))
        elif mode == "mr3":
            fn = krylov.mr_multi
        else:
            raise ValueError(f"unknown USOLVE mode: {mode}")

        def run_multi(As, xs, bs, c, out_nx=None):
            perfs = fn(As, xs, bs, c, out_nx=out_nx) if mode == "jacobi1" else fn(As, xs, bs, c)
            for p in perfs if self.reported() else ():
                self.perfs.append((mode, p))
            return perfs
        run_multi._supports_out_nx = (mode == "jacobi1")
        return run_multi

    def patch_flux(self, phi, name):
        """EllOps.patch_flux as one gather into the patch's space."""
        cells, slots, pos = self.patch_slots(name)
        parts = [(phi.c[j], pos[slots == j], cells[slots == j]) for j in range(self.e.S) if (slots == j).any()]
        return T(self.tr, self.pspace[name], np.array(self.tr.gather(self.pspace[name], parts), object))

    def patch_times(self, name, a, s):
        if not isinstance(s, T):
            return super().patch_times(name, a, s)
        sp = self.pspace[name]
        a = np.asarray(a, self.tr.dtype)
        c = _obj(a.shape[1:])
        for i in np.ndindex(*a.shape[1:]):
            c[i] = self.tr.const(np.ascontiguousarray(a[(slice(None),) + i]), sp)
        return T(self.tr, sp, c) * s

    def bslots(self, d, like):
        """Per-slot array, patch values on each patch's boundary slots, 0 elsewhere."""
        e, tr = self.e, self.tr
        nC = e.nCells
        tail = tuple(like.shape[1:])
        bd_info = getattr(self, "_bd_info", None)
        has_traced = any(k in d and isinstance(d[k], T) for k in e.ghost)
        if not has_traced:
            entries = []
            scalar_tail = len(tail) == 1 and tail[0] > 1
            for k, s in e.ghost.items():
                if k not in d:
                    continue
                if k not in self._bsl:
                    if bd_info is None:
                        bd_cells, bd_slots = np.nonzero(e.boundary)
                        bd_info = self._bd_info = (bd_cells, bd_slots, self.gk[bd_cells, bd_slots])
                    bd_cells, bd_slots, bd_gk = bd_info
                    lo = s.start - nC
                    sel = (bd_gk >= lo) & (bd_gk < s.stop - nC)
                    self._bsl[k] = bd_cells[sel], bd_slots[sel], bd_gk[sel] - lo
                cells, slots, pos = self._bsl[k]
                if not len(cells):
                    continue
                va = np.asarray(d[k], tr.dtype)
                if not np.any(va):
                    continue
                if scalar_tail and not (va.ndim == 0 or (va.ndim == 2 and va.shape[1] == 1)):
                    scalar_tail = False
                entries.append((cells, slots, pos, s.stop - s.start, va))
            if not entries:
                if isinstance(like, T):
                    return T(tr, like.space, np.full((e.S,) + tail, tr.imm(0.0), object))
                return np.broadcast_to(np.zeros(1, tr.dtype), (nC, e.S) + tail)
            if isinstance(like, T):
                sp_c = like.space
                z = tr.imm(0.0)
                c = np.full((e.S,) + tail, z, object)
                by_slot = {}
                for cells, slots, pos, n_f, va in entries:
                    if va.ndim == 0:
                        for sl in np.unique(slots):
                            sel = slots == sl
                            by_slot.setdefault(int(sl), []).append((cells[sel], va, True))
                    else:
                        bv = np.broadcast_to(va, (n_f, 1) if scalar_tail else ((n_f,) + tail))[pos]
                        for sl in np.unique(slots):
                            sel = slots == sl
                            by_slot.setdefault(int(sl), []).append((cells[sel], bv[sel], False))
                if scalar_tail:
                    for sl, items in by_slot.items():
                        col = np.zeros(nC, tr.dtype)
                        for cs, vals, is_sc in items:
                            col[cs] = vals if is_sc else vals[:, 0]
                        r = tr.const(col, sp_c)
                        c[sl, :] = r
                else:
                    for sl, items in by_slot.items():
                        for ti in np.ndindex(*tail):
                            col = np.zeros(nC, tr.dtype)
                            for cs, vals, is_sc in items:
                                col[cs] = vals if is_sc else vals[(slice(None),) + ti]
                            c[(sl,) + ti] = tr.const(col, sp_c)
                return T(tr, sp_c, c)
            if scalar_tail:
                base = np.zeros((nC, e.S, 1), tr.dtype)
                for cells, slots, pos, n_f, va in entries:
                    if va.ndim == 0:
                        base[cells, slots, 0] = va
                    else:
                        base[cells, slots, 0] = np.broadcast_to(va, (n_f, 1))[pos, 0]
                base.flags.writeable = False
                return np.broadcast_to(base, (nC, e.S) + tail)
            host = np.zeros((nC, e.S) + tail, tr.dtype)
            for cells, slots, pos, n_f, va in entries:
                bv = np.broadcast_to(va, (n_f,) + tail)[pos]
                host[cells, slots] = bv
            return host
        host_by_slot = {}
        parts = {}
        for k, s in e.ghost.items():
            if k not in d:
                continue
            v = d[k]
            if k not in self._bsl:
                if bd_info is None:
                    bd_cells, bd_slots = np.nonzero(e.boundary)
                    bd_info = self._bd_info = (bd_cells, bd_slots, self.gk[bd_cells, bd_slots])
                bd_cells, bd_slots, bd_gk = bd_info
                lo = s.start - nC
                sel = (bd_gk >= lo) & (bd_gk < s.stop - nC)
                self._bsl[k] = bd_cells[sel], bd_slots[sel], bd_gk[sel] - lo
            cells, slots, pos = self._bsl[k]
            if not isinstance(v, T):
                if len(cells):
                    va = np.asarray(v, tr.dtype)
                    if not np.any(va):
                        continue
                    bv = np.broadcast_to(va, (s.stop - s.start,) + tail)[pos]
                    for j in np.unique(slots).tolist():
                        on = slots == j
                        hj = host_by_slot.get(j)
                        if hj is None:
                            hj = host_by_slot[j] = np.zeros((nC,) + tail, tr.dtype)
                        hj[cells[on]] = bv[on]
                continue
            vc = np.broadcast_to(v.c, tail)
            for j in range(e.S):
                on = slots == j
                if not host_any(on, cells):
                    continue
                for ci in np.ndindex(*tail):
                    src = vc[ci]
                    if tr.space[src] is SCALAR:   # a patch-uniform traced value: give it the patch's space
                        src = tr.ew("add", _zeros(tr, self.pspace[k]), src)
                    parts.setdefault((j,) + ci, []).append((src, cells[on], pos[on]))
        cells_sp = self.pspace["__cells__"]
        out = _obj((e.S,) + tail)
        for idx in np.ndindex(*out.shape):
            g = tr.gather(cells_sp, parts[idx]) if idx in parts else None
            hj = host_by_slot.get(idx[0])
            if hj is not None:
                h = hj[(slice(None),) + idx[1:]]
                hc = tr.const(h, cells_sp) if host_any(h) else None
            else:
                hc = None
            out[idx] = g if hc is None else (hc if g is None else tr.ew("add", g, hc))
            if out[idx] is None:
                out[idx] = tr.imm(0.0)
        return T(tr, cells_sp, out)


def _zeros(tr, space):
    from .trace import _zero_vec
    return _zero_vec(tr, space)


def _zfill(tr, space, shape=()):
    c = np.empty(shape, object)
    for i in np.ndindex(*shape):
        c[i] = _zeros(tr, space)
    return c


# SIMPLE phases of one outer iteration, in order (ttfluid.solver.simple iterate: a marker label opens each; build(phase=True)).
# "tail" is the state writeback, the outputs and the convergence test after iterate. Index = the device phase id.
# turb_solve1 and 2 are the turbulence model's solves in its order (omega then k, epsilon then k).
# p_l1..p_l3 exist with build(phase=2) only: the multigrid cycle's work on coarse level 1, 2 and 3 or deeper, taken
# out of p_solve, which keeps the Krylov loop and the fine level (amg.Ops.mark).
PHASES = ("mom", "U_solve", "p_asm", "p_solve", "flux", "turb_asm", "turb_solve1", "turb_solve2", "tail",
          "p_l1", "p_l2", "p_l3")


class Program:
    def __init__(self, tr, cells, pspace, state, outs, perf_names, amg=False):
        self.code, self.space, self.dtype = tr.code, tr.space, tr.dtype
        self.src = tr.src               # trace.SRC: register -> solver source line (census only)
        self.slotfold = tr.slotfold     # register -> ELL slot k of a fold step (TracedOps._fold, machine.slot_extents)
        self.cells, self.pspace = cells, pspace
        self.state = state            # [(name, object array of registers)]
        self.outs = outs              # names of the per-iteration scalars, in 'out' order
        self.perf_names = perf_names
        self.trips = tr.trips
        self.phase_at = getattr(tr, "phase_at", {})   # build(phase=True): label -> PHASES index (encode.py C_PH / B_PH)
        self.amg = bool(amg)


def amg_setup(ops, owner, log=print, kind="pairwise", shape=None, chip_cores=None, depth=None):
    """Multigrid levels for the pressure PCG: pairwise aggregates on the face graph weighted by |Sf| deltaCoeffs
    (the p Laplacian at uniform rAU), never across `owner` cores. kind "matched": the handshake matching of the host
    model (amg.matched, about 8 cells per aggregate and level, down to 18 rows a core), with the cycle `shape`
    (`part=core|chip|global` sets the matching partition: `chip` aggregates across cores inside a chip so anisotropic
    boundary layers are not split by core cuts; `mc` overrides max_coarse); chip_cores: its coarse levels drop the
    couplings between two chips; depth: at most this many coarse levels."""
    from . import amg
    from .. import _native
    e = ops.e
    if kind == "matched" and _native.get_lib() is not None:
        w = (e.magSf, e.dc)
    else:
        w = np.where(e.internal, np.asarray(e.magSf, np.float64) * np.asarray(e.dc, np.float64), 0.0)
    if kind == "matched":
        passes = int(shape.get("agg", 3)) if shape else 3
        part_mode = shape.get("part", "core") if shape else "core"
        if part_mode == "core":
            part = owner
        elif part_mode == "chip":
            part = (owner // chip_cores) if chip_cores else np.zeros_like(owner)
        elif part_mode == "global":
            part = np.zeros_like(owner)
        else:
            raise ValueError(f"amg_shape part={part_mode!r}: expected core, chip, or global")
        max_coarse = int(shape["mc"]) if (shape and "mc" in shape) else 18 * (int(np.max(owner)) + 1)
        aggs = amg.matched(ops.cnbr, e.internal, w, part, passes=passes, max_coarse=max_coarse, depth=depth)
    else:
        assert depth is None, "--amg-depth: --amg-kind sa or matched"
        aggs = amg.pairwise(ops.cnbr, e.internal, w, owner)
    levels = amg.build(ops.cnbr, e.internal, aggs, w, shape=shape, owner=owner if kind == "matched" else None,
                       chip_cores=chip_cores if kind == "matched" else None)
    log(f"amg: levels {[e.nCells] + [L.nc for L in levels]}, coarse slots {[L.S for L in levels]}"
        + (f", fine couplings cut at the chip boundary {[L.cut for L in levels]}" if any(L.cut for L in levels) else ""))
    return levels


def sa_setup(ops, owner, smoothed=99, log=print, chip_cores=None, depth=None, min_core=0):
    """Smoothed-aggregation levels (ttfluid.resident.sa) built from the geometric p Laplacian (face weights |Sf| deltaCoeffs, the
    pairwise setup's), on the program's own fine ELL layout, aggregates never across `owner` cores. chip_cores (a mesh):
    the coarse levels are chip-local (sa.setup)."""
    import scipy.sparse as sp
    from . import sa
    e = ops.e
    n = len(owner)
    w = np.where(e.internal, np.asarray(e.magSf, np.float64) * np.asarray(e.dc, np.float64), 0.0)
    rows = np.repeat(np.arange(n), ops.cnbr.shape[1])
    m = np.asarray(e.internal, bool).ravel()
    A = sp.csr_matrix((np.r_[w.sum(axis=1) + 1e-12 * w.max(), -w.ravel()[m]],
                       (np.r_[np.arange(n), rows[m]], np.r_[np.arange(n), ops.cnbr.ravel()[m]])), shape=(n, n))
    levels, lmax = sa.setup(A, owner, smoothed=smoothed, nbr=ops.cnbr, mask=e.internal, chip_cores=chip_cores, depth=depth, min_core=min_core)
    log(f"amg sa: levels {[n] + [L.nc for L in levels]}, coarse slots {[L.S for L in levels]}, lmax "
        f"{[round(x, 3) for x in lmax]}")
    return levels, lmax


class SALevels(list):
    """ttfluid.resident.sa levels plus their frozen Chebyshev bounds (krylov.amg_pcg picks sa.Ops for these) and cycle shape."""
    lmax = None
    vshape = None


def _outs_when_final(code):
    """Move each output of the step up to where its value is final: behind its last definition and behind every loop
    or branch that spans that point. A solve's iteration count is final when its loop ends, and written at the end of
    the step it held one L1 tile on every core through everything after it (the U solves' counts through the whole
    pressure solve). The row is the same: the encoder lays it out in the order of Program.outs."""
    for name in [ins[1] for ins in code if ins[0] == "out" and ins[1] != "outer"]:
        j = next(i for i, ins in enumerate(code) if ins[0] == "out" and ins[1] == name)
        r = code[j][2]
        pos = 1 + max((i for i in range(j) if r in uses_defs(code[i])[1]), default=j)
        labels = {ins[1]: i for i, ins in enumerate(code) if ins[0] == "label"}
        spans = [sorted((i, labels[ins[-1]])) for i, ins in enumerate(code) if ins[0] in ("jump", "jumpif")]
        while True:
            end = max((hi + 1 for lo, hi in spans if lo < pos <= hi), default=pos)
            if end == pos:
                break
            pos = end
        if pos < j:
            code.insert(pos, code.pop(j))


def build(solver, max_outer=2000, amg_owner=None, amg_kind="pairwise", amg_smoothed=99, amg_stack=False, amg_lag=1, amg_lag_warm=0,
          amg_chip_cores=None, amg_depth=None, amg_min_core=0, phase=False, amg_vshape=None, start=None, reuse_gu=False):
    """start: a saved state (name -> array, as a run leaves it) to start from in place of the solver's own."""
    if start is not None and getattr(solver, "adjust", False):
        # the time step and the averaged time are scalars of the program, not state yet
        raise NotImplementedError("adjustTimeStep: a run cannot start from a saved state on the device yet")
    tr = Tracer(solver.ops.dtype)
    if phase:   # a label (a block boundary every pass keeps) opens each phase; the encoder puts a marker on it
        tr.phase_at = {}

        def mark(name):
            L = tr.new_label()
            tr.label(L)
            tr.phase_at[L] = PHASES.index(name)
        solver.phase_hook = mark
        if phase == 2:
            tr.phase_level = lambda l: mark(("p_solve", "p_l1", "p_l2", "p_l3")[min(l, 3)])
    m = solver.mesh
    ops = solver.ops
    assert isinstance(ops, EllOps)
    cells = Space("cells", m.nCells)
    pspace = {p.name: Space("patch:" + p.name, p.size, p.faceCells) for p in m.patches if p.type not in NO_BC}
    for p in m.patches:
        if p.name in pspace:
            tr.index_space[id(p.faceCells)] = pspace[p.name]
    tr.index_space[id(ops.cnbr)] = cells
    tops = TracedOps(ops, tr, dict(pspace, __cells__=cells))
    if krylov.USOLVE == "rbgs1" or krylov.TSOLVE == "rbgs":
        rb_plan = krylov.RBPlan(m, ops, cells)
        tops.rb_plan = rb_plan
        if rb_plan.valid:
            pspace[rb_plan.red_sp.name] = rb_plan.red_sp
            pspace[rb_plan.blk_sp.name] = rb_plan.blk_sp
    if amg_owner is not None and amg_kind == "sa":
        from . import sa
        levels, lmax = sa_setup(ops, np.asarray(amg_owner), amg_smoothed, chip_cores=amg_chip_cores, depth=amg_depth, min_core=amg_min_core)
        tops.amg_levels = SALevels(sa.attach(tr, levels, cells, stack=amg_stack, owner=np.asarray(amg_owner)))
        tops.amg_levels.lmax = lmax
        tops.amg_levels.vshape = amg_vshape   # sa.Ops cycle shape (None: 3/3/8 V)
        for L in tops.amg_levels:          # Layout places every space the Program lists
            for sp_ in ([L.space] + L.apc + L.acc + L.gspaces + [c[0] for c in L.mchunks] if L.gspaces else [L.space, L.apspace, L.acspace]):
                pspace[sp_.name] = sp_
    elif amg_owner is not None:
        # across chips the matched levels drop the coarse couplings between two chips (amg.Level); pairwise has no cut
        assert amg_kind == "matched" or amg_chip_cores is None or int(np.max(amg_owner)) < amg_chip_cores, \
            "multigrid cut at the chip boundary: --amg-kind sa or matched"
        from . import amg
        tops.amg_levels = amg.attach(tr, amg_setup(ops, np.asarray(amg_owner), kind=amg_kind,
                                                   shape=amg_vshape if amg_kind == "matched" else None,
                                                   chip_cores=amg_chip_cores, depth=amg_depth), cells,
                                     stack=amg_stack and amg_kind == "matched", owner=np.asarray(amg_owner))
        for L in tops.amg_levels:          # Layout places every space the Program lists
            pspace[L.space.name] = L.space
            for sp_ in L.fspaces + [c[0] for c in (L.gchunks or []) + (L.mchunks or [])]:
                pspace[sp_.name] = sp_

    # ---- the state: every field's cells and patch values, and the flux
    state = []

    def wrap(name, arr, space):
        arr = np.asarray(arr, tr.dtype)
        lead = arr.shape[0]
        assert lead == space.n, (name, arr.shape, space)
        c = _obj(arr.shape[1:])
        for i in np.ndindex(*arr.shape[1:]):
            r = tr.reg(space)
            tr.code.append(("state", r, np.ascontiguousarray(arr[(slice(None),) + i])))
            c[i] = r
        state.append((name, c))
        return T(tr, space, c)

    getattr(solver, "program_window", lambda n: None)(max_outer)     # state that is a table over the run's steps
    holders = []   # (name, get, set)
    for f in solver.fields():
        holders.append((f.name, (lambda f=f: f.internal), (lambda v, f=f: setattr(f, "internal", v)), cells))
        for k, b in f.bc.items():
            holders.append((f"{f.name}.{k}", (lambda b=b: b.value), (lambda v, b=b: setattr(b, "value", v)),
                            pspace[k]))
    fractions = set()
    for f in solver.fields():     # stored inflow fractions (fields.InletOutlet.w) are carried from iteration to iteration
        for k, b in f.bc.items():
            if hasattr(b, "w"):
                holders.append((f"{f.name}.{k}.w", (lambda b=b: b.w), (lambda v, b=b: setattr(b, "w", v)), pspace[k]))
                fractions.add(f"{f.name}.{k}.w")
    holders.append(("phi", lambda: solver.phi, lambda v: setattr(solver, "phi", v), cells))
    for name, get, put, patch in getattr(solver, "state_holders", lambda: ())():
        # state a solver carries beside its fields (a compressible solver's density): cells, or a patch's faces
        holders.append((name, get, put, cells if patch is None else pspace[patch]))
    if getattr(solver, "ddt", None) == "backward":
        # the level before the old one: fields, U's patch values, flux
        x00, U00b, _ = solver.old_old()
        for n in x00:
            holders.append((f"{n}_00", (lambda n=n: solver.old[0][n]), (lambda v, n=n: solver.old[0].__setitem__(n, v)),
                            cells))
        for k in U00b:
            holders.append((f"U_00.{k}", (lambda k=k: solver.old[1][k]), (lambda v, k=k: solver.old[1].__setitem__(k, v)),
                            pspace[k]))
        holders.append(("phi_00", lambda: solver.old[2], lambda v: solver.old.__setitem__(2, v), cells))
    for fname, (_, prime2) in (getattr(solver, "averages", None) or {}).items():
        # fieldAverage: the means are state, zero before the first step (its weight is 1)
        x = np.asarray(getattr(solver, fname).internal)
        solver.means.setdefault(fname + "Mean", np.zeros_like(x))
        if prime2:
            solver.means.setdefault(fname + "Prime2Mean", np.zeros(x.shape[:1] + ((6,) if x.ndim > 1 else ()), x.dtype))
    for key in getattr(solver, "means", {}):
        holders.append((key, (lambda key=key: solver.means[key]), (lambda v, key=key: solver.means.__setitem__(key, v)),
                        cells))
    for pname, b in solver.U.bc.items():
        if hasattr(b, "start"):
            # turbulentInlet: the patch value is state already; its random numbers come from the generator single
            # precision runs exactly (fields.small_random), whose three integers per value are state too
            if getattr(b, "small", None) is None:
                b.use_small_random()
            b.small = [np.asarray(x, tr.dtype) for x in b.small]
            for j in range(3):
                holders.append((f"U.{pname}.rng{j}", (lambda b=b, j=j: b.small[j]),
                                (lambda v, b=b, j=j: b.small.__setitem__(j, v)), pspace[pname]))
    damped = getattr(solver, "lts", False) and solver.damping_coeff < 1
    counted = (bool(getattr(solver, "averages", None)) or getattr(solver, "ddt", None) == "backward" or damped
               or getattr(solver, "counts_steps", False))
    if counted:
        # the steps done over all runs: the weight of the means and backward's second-order part hang on it, and a
        # run started from a saved state goes on counting
        solver.steps = np.full(len(solver.p.internal), float(getattr(solver, "time", 0)))
        holders.append(("steps", (lambda: solver.steps), (lambda v: setattr(solver, "steps", v)), cells))
    for name, get, put, sp in holders if start is not None else ():
        if name in start:
            now = np.asarray(get())
            put(np.asarray(start[name], now.dtype).reshape(now.shape))
    for name, get, put, sp in holders:
        put(wrap(name, get(), sp))

    # PIMPLE with several outer correctors: a history row has 15 values, so it carries the final corrector's solves
    tops.reported = lambda: getattr(solver, "final", True)
    solver.ops = tops
    if solver.turb is not None:
        solver.turb.ops = tops
        if hasattr(solver.turb, "_bound_apply"):
            solver.turb.bound = solver.turb._bound_apply

    OUTER, END = tr.new_label(), tr.new_label()
    one = T(tr, SCALAR, np.array(tr.imm(1.0), object))
    IT = krylov.Var(one * 0.0)
    if amg_lag > 1 and amg_owner is not None and amg_kind in ("sa", "matched", "pairwise"):
        # lagged Galerkin (krylov.amg_pcg): solve counter and the coarse operators' registers, zero until the first
        # solve computes them
        z = lambda sp, shape=(): T(tr, sp, _zfill(tr, sp, shape))
        store = []
        for L in tops.amg_levels:
            if getattr(L, "gspaces", None):
                offs = [z(g) for g in L.gspaces]
            elif getattr(L, "gchunks", None):
                offs = [z(g) for g, _, _, _ in L.gchunks]
            else:
                offs = [z(L.space, (L.S,))]
            store.append((krylov.Var(z(L.space)), [krylov.Var(o) for o in offs]))
        # the counter starts at -warm: the first warm + 1 solves all recompute (the transient), then one in amg_lag
        tops.amg_levels.lag = (amg_lag, krylov.Var(one * float(-amg_lag_warm)), store)
    if getattr(solver, "outer_control", None):
        raise NotImplementedError("the device program with PIMPLE residualControl: the number of outer correctors of "
                                  "a step would depend on the state")
    refused = getattr(solver, "program_refusals", lambda: [])()
    if refused:
        raise NotImplementedError(f"the device program of {solver.application} with " + ", ".join(refused)
                                  + ": taken by the host solver only")
    adjust = getattr(solver, "adjust", False)
    fit_write = adjust and getattr(solver, "write_interval", None) is not None
    if adjust:
        # adjustTimeStep: the time step is carried like the step counter. The Courant number is a maximum over all
        # cells (Machine._expand_extrema). The step before the old one equals the step the last iteration took.
        DT, AT = krylov.Var(one * float(solver.deltaT)), krylov.Var(one * float(getattr(solver, "averaged_time", 0.0)))
    if fit_write:
        T_NOW = krylov.Var(one * float(solver.t))
        WI = krylov.Var(one * float(solver.write_index))
    # Reuse grad(U) from KOmegaSST.correct() in the next iteration's momentum(): U and its patches are
    # untouched between the end of correct_pressure() and the next momentum(), so this is bit-exact.
    carry_gu = (bool(reuse_gu) and getattr(solver, "turb", None) is not None
                and type(solver.turb).__name__ == "KOmegaSST"
                and getattr(solver, "algorithm", None) == "SIMPLE"
                and getattr(solver, "mean_force", None) is None
                and not adjust)
    carry_gp = (bool(reuse_gu) and getattr(solver, "algorithm", None) == "SIMPLE"
                and getattr(solver, "thermo", None) is None
                and not adjust)
    if reuse_gu:
        solver._reuse_grad = True
        if getattr(solver, "turb", None) is not None:
            solver.turb._reuse_grad = True
    if carry_gu:
        _u_bc_saved = {n: b.value for n, b in solver.U.bc.items()}
        solver.U.correct_bc()
        gU0, _ = solver.ops.grad(solver.U)
        for n, v in _u_bc_saved.items():
            solver.U.bc[n].value = v
        GU = krylov.Var(gU0)
    if carry_gp:
        _p_bc_saved = {n: b.value for n, b in solver.p.bc.items()}
        solver.p.correct_bc()
        gp0, _ = solver.ops.grad(solver.p, need_b=False)
        for n, v in _p_bc_saved.items():
            solver.p.bc[n].value = v
        GP = krylov.Var(gp0)
    tr.label(OUTER)
    if carry_gu:
        solver.U.grad_held = (GU.t, None)
        solver.U._last_grad = None
    if carry_gp:
        solver.p.grad_held = GP.t
        solver.p._last_grad = None
    steps = solver.steps if counted else None
    if adjust:
        solver.deltaT = solver.deltaT0 = DT.t
        solver.first = 1.0 - np.minimum(IT.t, 1.0)       # setInitialDeltaT.H: before the first step of a run only
        solver.averaged_time = AT.t                      # fieldAverage weights by time, not by steps
    if fit_write:
        solver.t, solver.write_index = T_NOW.t, WI.t
    elif getattr(solver, "averages", None):
        solver.average_weight = 1.0 / (steps + 1.0)
    if getattr(solver, "ddt", None) == "backward":
        # the very first step is Euler: the second-order part is weighted by min(steps done, 1)
        solver.w00 = np.minimum(steps, 1.0)
    if damped:
        # setRDeltaT damps from the third step of a run on: the weight is min(max(steps done - 1, 0), 1)
        solver.damp_w = np.minimum(np.maximum(steps - 1.0, 0.0), 1.0)
    res = solver.iterate()
    if carry_gu:
        lg = getattr(solver.U, "_last_grad", None)
        assert lg is not None, "reuse_gu: turbulence step did not record U._last_grad"
        GU.set(lg[0])
        solver.U._last_grad = None
    if carry_gp:
        lgp = getattr(solver.p, "_last_grad", None)
        assert lgp is not None, "reuse_gu: correct_pressure did not record p._last_grad"
        GP.set(lgp)
        solver.p._last_grad = None
    if counted:
        solver.steps = steps + 1.0
    if phase:
        solver.phase_hook("tail")
        solver.phase_hook = None

    # ---- a stored inflow fraction the step refreshes before anything reads it carries nothing from one iteration to
    # the next (U's and omega's under SIMPLE; k's is read by grad(k) before k's matrix is built and stays state). It
    # is not state then: a state register is live through the whole program, one L1 tile a core
    read = {r for ins in tr.code for r in uses_defs(ins)[0]}
    dead = [i for i, ((name, *_), (_, c)) in enumerate(zip(holders, state))
            if name.endswith(".w") and name in fractions and not read & set(c.ravel())]
    gone = {r for i in dead for r in state[i][1].ravel()}
    tr.code[:] = [ins for ins in tr.code if not (ins[0] == "state" and ins[1] in gone)]
    for i in reversed(dead):
        del holders[i], state[i]

    # ---- write the new state back into the state registers (through temporaries where a new value is itself a
    # state register about to be overwritten)
    state_regs = {r for _, c in state for r in c.ravel()}
    moves = []
    for (name, get, put, sp), (_, c) in zip(holders, state):
        new = get()
        nc = np.broadcast_to(new.c, c.shape) if isinstance(new, T) else None
        for i in np.ndindex(*c.shape):
            src = nc[i] if nc is not None else tr.const(np.broadcast_to(np.asarray(new, tr.dtype),
                                                                        (sp.n,) + c.shape)[(slice(None),) + i], sp)
            if tr.space[src] is SCALAR and sp is not SCALAR:
                src = tr.ew("add", _zeros(tr, sp), src)
            if src != c[i]:
                moves.append((c[i], src))
    tmp = {}
    for dst, src in moves:
        if src in state_regs:
            t = tr.reg(tr.space[src])
            tr.copy(t, src)
            tmp[src] = t
    for dst, src in moves:
        tr.copy(dst, tmp.get(src, src))

    outs = []
    for k, v in res.items():
        tr.out(k, v.c[()])
        outs.append(k)
    for i, (kind, perf) in enumerate(tops.perfs):
        tr.out(f"its{i}", perf.iterations.c[()])
        outs.append(f"its{i}")
    if adjust:
        dt, at = solver.deltaT, solver.averaged_time
        DT.set(dt)
        if isinstance(at, T):
            AT.set(at)
        tr.out("deltaT", DT.c[()])
        outs.append("deltaT")
    if fit_write:
        T_NOW.set(solver.t)
        WI.set(solver.write_index)
    it = IT.t + 1.0
    IT.set(it)
    tr.out("outer", IT.c[()])
    outs.append("outer")
    _outs_when_final(tr.code)
    # A diverged run ends here, at the first outer iteration with a residual that is not finite, and its history row
    # says which (run_mesh prints DIVERGED and exits 4). Without this exit no test of any loop is ever true again (a
    # comparison with NaN is false), so every solve of every later iteration runs to its maxIter: a run that looks
    # hung and costs the whole iteration budget at five times the healthy pace. x - x is 0 for a finite x and NaN for
    # an infinite or NaN one, and "!= 0" reads NaN as true on the SFPU, in BRISC soft-float and in the emulators,
    # where an ordered comparison with NaN does not agree between them. A finite run never takes this branch.
    bad = None
    for k, v in res.items():
        nf = np.not_equal(v - v, 0.0)
        bad = nf if bad is None else bad + nf
    if bad is not None:
        tr.jumpif(bad.c[()], END)
    rc = solver.case.residual_control()
    from ttfluid.solver.simple import _lookup
    conv = None
    for k, v in res.items():
        crit = _lookup(rc, k)
        if crit is not None:
            ok = v <= crit
            conv = ok if conv is None else conv * ok
    if conv is not None:
        tr.jumpif(conv.c[()], END)
    tr.jumpif((IT.t < float(max_outer)).c[()], OUTER)
    tr.label(END)
    tr.code.append(("keep", sorted(state_regs)))     # the state is the program's result: live at the end
    return Program(tr, cells, pspace, state, outs, [k for k, _ in tops.perfs],
                   amg=bool(getattr(tops, "amg_levels", None)))


def apply_state(solver, state, iterations):
    """Load a program's state (name -> array) into a host solver, e.g. to write the fields in OpenFOAM format."""
    level = getattr(solver, "state_levels", lambda s: {})(state)      # a pressure the device holds less its level
    for f in solver.fields():
        f.internal = np.asarray(state[f.name], np.float64) + level.get(f.name, 0.0)
        for k, b in f.bc.items():
            b.value = np.asarray(state[f"{f.name}.{k}"], np.float64) + level.get(f"{f.name}.{k}", level.get(f.name, 0.0))
    solver.phi = state["phi"]
    for name, _, put, _ in getattr(solver, "state_holders", lambda: ())():
        put(np.asarray(state[name], np.float64))
    solver.time = iterations

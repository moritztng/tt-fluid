"""linsolve.pcg / linsolve.pbicgstab as traced programs: the iteration loop and OpenFOAM's convergence test become
device control flow (labels, a jump back, conditional exits), so a whole linear solve runs without the host.

Same arithmetic as solver/ttfluid/solver/linsolve.py, one change of form: the first iteration is not peeled. PCG starts from
p = 0, rho_old = 1, so p = w + rho * 0 = w; BiCGStab from p = v = 0, alpha = omega = rho = 1, so p = r + beta * 0 = r.
Both are exact in floating point (x + 0 = x).
"""
import os

import numpy as np

from ttfluid.solver import linsolve
from ttfluid.solver.linsolve import Perf, SMALL

from .trace import SCALAR, T, _obj


class Var:
    """A loop-carried value: fixed registers, written by copies. `.t` refers to the registers, it is not a snapshot:
    read every old value a step needs before the step's `.set`."""

    def __init__(self, t):
        tr = t.tr
        self.tr, self.space = tr, t.space
        self.c = _obj(t.c.shape)
        for i in np.ndindex(*t.c.shape):
            r = tr.reg(tr.space[t.c[i]])
            tr.copy(r, t.c[i])
            self.c[i] = r

    @property
    def t(self):
        return T(self.tr, self.space, self.c.copy())

    def set(self, t):
        for i in np.ndindex(*self.c.shape):
            src = t.c[i] if isinstance(t, T) else t
            self.tr.copy(self.c[i], src)


def _scalar(tr, v):
    return T(tr, SCALAR, np.array(tr.imm(v), object))


def _vsmall(tr):
    """SolverPerformance::vsmall_ (the singularity test of PBiCGStab's rho): VSMALL of the program's precision. The
    double value 1e-300 is 0.0 as an fp32 constant, and `|rho| < 0` is never true: the test was dead on the device."""
    return linsolve.vsmall(tr.dtype)


def _converged(r, r0, c, rho=None, floor=None):
    """r < tolerance or (relTol > 0 and r < relTol r0), as a 0/1 scalar; with a floor (`_floor`), r < floor as well.
    A CG passes its rho = r.(M r), which ends the solve once |rho| < VSMALL (negative on OpenFOAM's pressure matrix,
    hence the magnitude). OpenFOAM has that exit in PBiCGStab only and needs none in double precision."""
    hit = r < c.tolerance
    if floor is not None:
        hit = np.maximum(hit, r < floor)
    if c.relTol > 0:
        hit = np.maximum(hit, r < c.relTol * r0)
    if rho is not None:
        hit = np.maximum(hit, np.abs(rho) < _vsmall(r.tr))
    return hit


def _floor(A, x, b, nf):
    """linsolve.floor of this system as a scalar of the program (None with linsolve.FLOOR = 0: nothing is traced)."""
    return linsolve.floor(A.d, x, b, nf, float(np.finfo(x.tr.dtype).eps)) if linsolve.FLOOR else None


def _alpha(rho, r0v):
    """BiCGStab's alpha = rho / r0.v, 0 on a zero r0.v (`_dead` then ends the solve after the pass)."""
    return rho / r0v if not linsolve.FLOOR else np.where(np.abs(r0v) > 0.0, rho / r0v, 0.0)


def _dead(*dens):
    """1 when a denominator of the recurrence (BiCGStab's r0.v, t.t) is exactly zero or not a number: the solve ends
    with this pass. None with linsolve.FLOOR = 0."""
    hit = None
    for d in dens if linsolve.FLOOR else ():
        z = 1.0 - (np.abs(d) > 0.0)
        hit = z if hit is None else np.maximum(hit, z)
    return hit


def _norm_factor(A, x, b, Ax):
    t = A.sumA() * x.mean()
    return np.abs(Ax - t).sum() + np.abs(b - t).sum() + SMALL


JOINT = False   # pcg, amg_pcg: the residual norm and the next iteration's rho leave in one cross-core reduction
CG1 = False     # pcg, amg_pcg as _pcg_cg1 (one reduction per iteration; needs Machine(joint_red=True) to pay)
BJOINT = False  # pbicgstab as _pbicgstab_joint (three cross-core reductions per iteration, not five)
USOLVE = "bicgstab"  # multi-component asymmetric U solve: bicgstab | bicgstab3 | bicgstab3s | jacobi1 | jacobi3 | rbgs1 | mr3
TSOLVE = "bicgstab"  # single-component asymmetric k/omega solve: bicgstab | jacobi | rbgs | mr
UCAD = 1             # exit-test cadence for jacobi1/jacobi3/jacobi (sweeps per residual check; exit always tests true residual)
UOMEGA = 1.0         # Jacobi relaxation weight (float or comma-separated cyclic weights, e.g. "1.6,0.65,1.0")
UBREAK = False       # broken-arm gate toggle: corrupts Uy slot-0 gather in off_matvec_multi (must FAIL parity/residual)


def _uomega_seq(omega):
    """Parse UOMEGA (float, tuple/list, or comma-separated string like '1.6,0.65,1.0') into a non-empty tuple of floats."""
    if isinstance(omega, str):
        ws = tuple(float(s) for s in omega.split(",") if s.strip())
        return ws or (1.0,)
    if isinstance(omega, (tuple, list)):
        return tuple(float(x) for x in omega) or (1.0,)
    return (float(omega),)


def pcg(A, x, b, c):
    if CG1:
        return _pcg_cg1(A, x, b, c)
    if JOINT:
        return _pcg_joint(A, x, b, c)
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    END, LOOP = tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    P, RHO_OLD, IT, RES = Var(np.zeros_like(x)), Var(_scalar(tr, 1.0)), Var(_scalar(tr, 0.0)), Var(r0)
    rD = 1.0 / A.d
    # rho = r.w for the next pass is taken right after the residual sum of the same r, so the two global sums can share
    # one reduction (a cross-chip all-gather on a mesh); same values, same order as taking it at the loop's top
    w = rD * r
    W, RHO = Var(w), Var(r @ w)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    tr.trips[LOOP] = 300     # a pressure solve takes hundreds of passes, the others a handful
    tr.label(LOOP)
    tr.jumpif((IT.t >= float(c.maxIter)).c[()], END)
    r, w, rho = R.t, W.t, RHO.t
    p = w + (rho / RHO_OLD.t) * P.t
    q = A(p)
    alpha = rho / (p @ q)
    X.set(X.t + alpha * p)
    rn = r - alpha * q
    R.set(rn)
    P.set(p)
    RHO_OLD.set(rho)
    it = IT.t + 1.0
    IT.set(it)
    wn = rD * rn
    W.set(wn)
    a, g = np.abs(rn), rn * wn
    sa, sg = a.sum(), g.sum()
    res = sa / nf
    RES.set(res)
    RHO.set(sg)
    done = _converged(res, r0, c, sg, fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    tr.jumpif(done.c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def _pcg_cg1(A, x, b, c, M=None, maxit=None):
    """PCG (Jacobi unless M is given: amg_pcg passes its V-cycle) in the Chronopoulos-Gear form: one SpMV (w = A u, u = rD r) and ONE cross-core reduction per
    iteration, |r|, gamma = r.u and delta = w.u as three adjacent sums (Machine(joint_red=True) sends them together).
    s = A p is carried by the recurrence s = w + beta s. The same iterates as pcg in exact arithmetic, rounded
    differently; the residual it tests is the same |r| of the updated r, so iteration counts match up to rounding.
    One extra SpMV per solve: A u0 before the loop (the last iteration's w is computed and not used). The loop has one
    exit branch, converged or maxIter (maxIter is a Python constant, so a non-positive one skips the loop at trace time).
    With M = a V-cycle the extra application before the loop is one V-cycle, and so is the unused one at the exit."""
    tr = x.tr
    maxit = float(c.maxIter if maxit is None else maxit)
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    END, LOOP = tr.new_label(), tr.new_label()
    if M is None:
        rD = 1.0 / A.d
        M = lambda v: rD * v
    u = M(r)
    w = A(u)
    gam, dlt = r @ u, w @ u
    X, R, U, W = Var(x), Var(r), Var(u), Var(w)
    P, S, IT, RES = Var(np.zeros_like(x)), Var(np.zeros_like(x)), Var(_scalar(tr, 0.0)), Var(r0)
    GAM, ALPHA, BETA = Var(gam), Var(gam / dlt), Var(_scalar(tr, 0.0))
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    if maxit <= 0:
        tr.jump(END)
    tr.trips[LOOP] = 300
    tr.label(LOOP)
    beta, alpha = BETA.t, ALPHA.t
    p = U.t + beta * P.t
    s = W.t + beta * S.t
    X.set(X.t + alpha * p)
    rn = R.t - alpha * s
    R.set(rn)
    P.set(p)
    S.set(s)
    it = IT.t + 1.0
    IT.set(it)
    un = M(rn)
    wn = A(un)
    a, g, d = np.abs(rn), rn * un, wn * un
    sa, sg, sd = a.sum(), g.sum(), d.sum()
    bn = sg / GAM.t
    ALPHA.set(sg / (sd - bn * sg / alpha))
    BETA.set(bn)
    GAM.set(sg)
    U.set(un)
    W.set(wn)
    res = sa / nf
    RES.set(res)
    done = _converged(res, r0, c, sg, fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    # the maxIter test rides on the exit test: one branch (one C -> B, N round) per iteration, not two
    tr.jumpif((done + (it >= maxit)).c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def _pcg_joint(A, x, b, c):
    """pcg with rho = r.(rD r) of iteration k + 1 computed at the end of iteration k, beside the residual norm, so the
    two sums are adjacent reduces the lowering sends as one (Machine(joint_red=True)). Same values in the same order:
    rho is the same sum of the same products, only earlier (the last one, past the exit, is never read)."""
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    END, LOOP = tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    P, RHO_OLD, IT, RES = Var(np.zeros_like(x)), Var(_scalar(tr, 1.0)), Var(_scalar(tr, 0.0)), Var(r0)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    rD = 1.0 / A.d
    RHO = Var(r @ (rD * r))
    tr.trips[LOOP] = 300
    tr.label(LOOP)
    tr.jumpif((IT.t >= float(c.maxIter)).c[()], END)
    r = R.t
    w = rD * r
    rho = RHO.t
    p = w + (rho / RHO_OLD.t) * P.t
    q = A(p)
    alpha = rho / (p @ q)
    X.set(X.t + alpha * p)
    R.set(r - alpha * q)
    P.set(p)
    RHO_OLD.set(rho)
    it = IT.t + 1.0
    IT.set(it)
    rn = R.t
    a, g = np.abs(rn), rn * (rD * rn)
    sa, sg = a.sum(), g.sum()
    res = sa / nf
    RHO.set(sg)
    RES.set(res)
    done = _converged(res, r0, c, sg, fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    tr.jumpif(done.c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def cycle(A, levels):
    """The multigrid cycle of `levels` on A (aggregates fixed at setup, coarse operators summed from A at the start
    of the solve, or lagged): ops with ops.vcycle(r), the preconditioner of amg_pcg and of pbicgstab(M=)."""
    from . import amg, sa
    tr = A.d.tr
    # Exact SSA cache: when PISO or non-orthogonal correctors reuse the identical traced
    # (A.d, A.off) SSA registers, coarse Galerkin operators are bit-identical and reused
    # (and lagged Galerkin counts distinct operator builds / timesteps rather than correctors).
    key = (id(levels), A.d.c[()], tuple(A.off.c.ravel()))
    cache = getattr(tr, "_amg_ops_cache", None)
    if cache is None:
        cache = tr._amg_ops_cache = {}
    ops = cache.get(key)
    if ops is None:
        if getattr(levels, "lag", None):
            # lagged Galerkin: the coarse operators are recomputed on one solve in `k` and kept in loop-carried
            # registers in between; the fine operator (the PCG's A and the fine smoother) is always the current one
            is_sa = getattr(levels, "lmax", None) is not None
            k, CNT, store = levels.lag
            SKIP = tr.new_label()
            tr.jumpif((CNT.t > 0.5).c[()], SKIP)
            if is_sa:
                fresh = sa.Ops(levels, levels.lmax, A.d, A.off, A.nbr, tr.dtype.type, shape=levels.vshape)
            else:
                fresh = amg.Ops(levels, A.d, A.off, A.nbr, tr.dtype.type)
            for (dv, ov), (d_, o_, _) in zip(store, fresh.A[1:]):
                dv.set(d_)
                for v, o in zip(ov, o_ if isinstance(o_, list) else [o_]):
                    v.set(o)
            tr.label(SKIP)
            c1 = CNT.t + 1.0
            CNT.set(c1 * (c1 < float(k)))
            if is_sa:
                ops = sa.Ops(levels, levels.lmax, A.d, A.off, A.nbr, tr.dtype.type, shape=levels.vshape,
                             coarse=[(dv.t, [v.t for v in ov] if levels[0].gspaces else ov[0].t) for dv, ov in store])
            else:
                coarse = []
                for L, (dv, ov) in zip(levels, store):
                    if getattr(L, "gchunks", None):
                        st = amg.Stacked([v.t for v in ov])
                        st.C, st.n = L.C, L.nc
                        coarse.append((dv.t, st))
                    else:
                        coarse.append((dv.t, ov[0].t))
                ops = amg.Ops(levels, A.d, A.off, A.nbr, tr.dtype.type, coarse=coarse)
        else:
            if getattr(levels, "lmax", None) is not None:      # smoothed aggregation (program.SALevels)
                ops = sa.Ops(levels, levels.lmax, A.d, A.off, A.nbr, tr.dtype.type, shape=levels.vshape)
            else:
                ops = amg.Ops(levels, A.d, A.off, A.nbr, tr.dtype.type)
        cache[key] = ops
    ops.mark = getattr(tr, "phase_level", None)
    return ops


def amg_pcg(A, x, b, c, levels):
    """pcg with a multigrid V-cycle (ttfluid.resident.amg, aggregates fixed at setup) as the preconditioner instead of Jacobi.
    The coarse operators are recomputed from A by summation at the start of every solve."""
    tr = x.tr
    ops = cycle(A, levels)
    maxit = min(c.maxIter, int(os.environ.get("CFD_AMG_MAXIT", 10 ** 9)))
    if isinstance(getattr(ops, "shape", None), dict) and ops.shape.get("outer") == "fcg1":
        return _amg_fcg1(A, x, b, c, ops.vcycle, maxit)
    if CG1:
        return _pcg_cg1(A, x, b, c, ops.vcycle, maxit)
    if JOINT:
        return _amg_joint(A, x, b, c, ops.vcycle, maxit)
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    shape = getattr(ops, "shape", None)
    rst = int(shape.get("rst", 0)) if isinstance(shape, dict) else 0
    rst_every = int(shape.get("rst_every", 0)) if isinstance(shape, dict) else 0
    END, LOOP = tr.new_label(), tr.new_label()
    CHECK = tr.new_label() if rst > 0 else END
    zero, one = np.zeros_like(x), _scalar(tr, 1.0)
    X, R = Var(x), Var(r)
    P, RHO_OLD, IT, RES = Var(zero), Var(one), Var(_scalar(tr, 0.0)), Var(r0)
    RST = Var(_scalar(tr, 0.0)) if rst > 0 else None
    SINCE = Var(_scalar(tr, 0.0)) if (rst > 0 and rst_every > 0) else None
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    if rst == 0 and maxit <= 0:
        tr.jump(END)
    tr.trips[LOOP] = 10
    tr.label(LOOP)
    if rst > 0:
        tr.jumpif((IT.t >= float(maxit)).c[()], END)
    r = R.t
    w = ops.vcycle(r)
    rho = r @ w
    p = w + (rho / RHO_OLD.t) * P.t
    q = A(p)
    pq = p @ q
    alpha = _alpha(rho, pq) if rst > 0 else rho / pq
    X.set(X.t + alpha * p)
    R.set(r - alpha * q)
    P.set(p)
    RHO_OLD.set(rho)
    it = IT.t + 1.0
    IT.set(it)
    res = np.abs(R.t).sum() / nf
    RES.set(res)
    done = _converged(res, r0, c, rho, fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    if SINCE is not None:
        since = SINCE.t + 1.0
        SINCE.set(since)
        done = np.maximum(done, since >= float(rst_every))
    if rst == 0:
        done = np.maximum(done, it >= float(maxit))
    tr.jumpif(done.c[()], CHECK)
    tr.jump(LOOP)
    if rst > 0:
        tr.label(CHECK)
        r_true = b - A(X.t)
        tres = np.abs(r_true).sum() / nf
        RES.set(tres)
        tfl = (0.5 / linsolve.FLOOR) * _floor(A, X.t, b, nf) if linsolve.FLOOR else None
        tdone = _converged(tres, r0, c, floor=tfl)
        if c.minIter > 0:
            tdone = tdone * (IT.t >= float(c.minIter))
        tdone = np.maximum(tdone, np.maximum(IT.t >= float(maxit), RST.t >= float(rst)))
        tr.jumpif(tdone.c[()], END)
        R.set(r_true)
        P.set(zero)
        RHO_OLD.set(one)
        RST.set(RST.t + 1.0)
        if SINCE is not None:
            SINCE.set(_scalar(tr, 0.0))
        tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def _amg_joint(A, x, b, c, M, maxit):
    """amg_pcg with the V-cycle of iteration k + 1 applied to the updated residual before the convergence test, so |r|
    and the next rho = r.M(r) are adjacent sums the lowering sends as one reduction (Machine(joint_red=True)): two
    cross-core reductions per iteration, not three, and the maxIter test rides on the exit branch. Every value is the
    one amg_pcg computes, in the same order, and the solve exits at the same iteration; the cost is the exiting
    iteration's V-cycle, computed and not used."""
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    END, LOOP = tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    P, RHO_OLD, IT, RES = Var(np.zeros_like(x)), Var(_scalar(tr, 1.0)), Var(_scalar(tr, 0.0)), Var(r0)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    if maxit <= 0:
        tr.jump(END)
    w = M(r)
    W, RHO = Var(w), Var(r @ w)
    tr.trips[LOOP] = 10
    tr.label(LOOP)
    rho = RHO.t
    p = W.t + (rho / RHO_OLD.t) * P.t
    q = A(p)
    alpha = rho / (p @ q)
    X.set(X.t + alpha * p)
    R.set(R.t - alpha * q)
    P.set(p)
    RHO_OLD.set(rho)
    it = IT.t + 1.0
    IT.set(it)
    rn = R.t
    wn = M(rn)
    a, g = np.abs(rn), rn * wn
    sa, sg = a.sum(), g.sum()
    RES.set(sa / nf)
    W.set(wn)
    RHO.set(sg)
    done = _converged(sa / nf, r0, c, sg, fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    tr.jumpif((done + (it >= float(maxit))).c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def _amg_fcg1(A, x, b, c, M, maxit):
    """Notay FCG(1) (truncated flexible CG, m=1) for nonsymmetric cycles (fine=post, l1=post, coarse=post):
    A-orthogonalises each preconditioned direction against the previous search direction using only 4 loop-carried
    vectors (X, R, P, W; q is consumed in the same iteration before M finishes) and 2 joint reductions per iteration
    ((p.q, p.r) and (|r|, w.q), fused as red2 under Machine(joint_red=True)). Exact for SPD M and avoids orthogonality
    loss when M is nonsymmetric."""
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0 = np.abs(r).sum() / nf
    END, LOOP = tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    P, D_OLD, IT, RES = Var(np.zeros_like(x)), Var(_scalar(tr, 1.0)), Var(_scalar(tr, 0.0)), Var(r0)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0, r0, c).c[()], END)
    if maxit <= 0:
        tr.jump(END)
    w0 = M(r)
    W, WQ = Var(w0), Var(_scalar(tr, 0.0))
    tr.trips[LOOP] = 10
    tr.label(LOOP)
    p = W.t - (WQ.t / D_OLD.t) * P.t
    q = A(p)
    a_pq, a_pr = p * q, p * R.t
    pq, pr = a_pq.sum(), a_pr.sum()
    alpha = pr / pq if not linsolve.FLOOR else np.where(np.abs(pq) > 0.0, pr / pq, 0.0)
    X.set(X.t + alpha * p)
    rn = R.t - alpha * q
    R.set(rn)
    P.set(p)
    D_OLD.set(pq)
    it = IT.t + 1.0
    IT.set(it)
    wn = M(rn)
    a_abs, a_wq = np.abs(rn), wn * q
    sa, swq = a_abs.sum(), a_wq.sum()
    res = sa / nf
    RES.set(res)
    W.set(wn)
    WQ.set(swq)
    done = _converged(res, r0, c, floor=fl)
    if c.minIter > 0:
        done = done * (it >= float(c.minIter))
    dead = _dead(pq)
    tr.jumpif((done + (it >= float(maxit)) if dead is None else done + (it >= float(maxit)) + dead).c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    x[...] = X.t
    return Perf(r0, RES.t, IT.t)


def pbicgstab(A, x, b, c, M=None):
    """M: the preconditioner applied to a residual (default Jacobi; a multigrid cycle's vcycle for a pressure
    equation that is not symmetric, where Jacobi needs hundreds of iterations and stalls in single precision)."""
    if BJOINT and M is None:
        return _pbicgstab_joint(A, x, b, c)
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0n = np.abs(r).sum() / nf
    END, LOOP, EXIT_S = tr.new_label(), tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    zero = np.zeros_like(x)
    P, V = Var(zero), Var(zero)
    one = _scalar(tr, 1.0)
    RHO, ALPHA, OMEGA = Var(one), Var(one), Var(one)
    IT, RES = Var(_scalar(tr, 0.0)), Var(r0n)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0n, r0n, c).c[()], END)
    if M is None:
        rD = 1.0 / A.d
        M = lambda v: rD * v
    r0 = r.copy()
    # rho = r0.r of the next pass sits beside |r| at the end of the loop (and t.t beside t.s), so --redm pairs each
    # into one reduction and reuses r / t without re-reading DRAM; same values, same order
    RHO_NEXT = Var(r0 @ r)
    tr.trips[LOOP] = 5
    tr.label(LOOP)
    tr.jumpif((IT.t >= float(c.maxIter)).c[()], END)
    rho = RHO_NEXT.t
    beta = (rho / RHO.t) * (ALPHA.t / OMEGA.t)
    RHO.set(rho)
    tr.jumpif((np.abs(rho) < _vsmall(tr)).c[()], END)
    p = R.t + beta * (P.t - OMEGA.t * V.t)
    P.set(p)
    y = M(p)
    v = A(y)
    V.set(v)
    r0v = r0 @ v
    alpha = _alpha(rho, r0v)
    ALPHA.set(alpha)
    s = R.t - alpha * v
    it = IT.t + 1.0
    IT.set(it)
    res = np.abs(s).sum() / nf
    RES.set(res)
    gate = (it >= float(c.minIter)) if c.minIter > 0 else None
    done = _converged(res, r0n, c, floor=fl)
    done = done if gate is None else done * gate
    tr.jumpif(done.c[()], EXIT_S)        # converged on s: x += alpha y, r = s, stop
    z = M(s)
    t = A(z)
    tt_, ts_ = t * t, t * s
    tt, ts = tt_.sum(), ts_.sum()
    omega = np.where(tt > 0, ts / tt, 0.0)
    OMEGA.set(omega)
    X.set(X.t + (alpha * y + omega * z))
    rn = s - omega * t
    R.set(rn)
    a, g = np.abs(rn), r0 * rn
    sa, rho_n = a.sum(), g.sum()
    res = sa / nf
    RES.set(res)
    RHO_NEXT.set(rho_n)
    done = _converged(res, r0n, c, floor=fl)
    done = done if gate is None else done * gate
    dead = _dead(r0v, tt)
    tr.jumpif((done if dead is None else np.maximum(done, dead)).c[()], END)
    tr.jump(LOOP)
    tr.label(EXIT_S)
    X.set(X.t + alpha * y)
    R.set(s)
    tr.label(END)
    x[...] = X.t
    return Perf(r0n, RES.t, IT.t)


def _pbicgstab_joint(A, x, b, c):
    """pbicgstab with its sums regrouped into three adjacent sets the lowering sends as one reduction each
    (Machine(joint_red=True)): r0.v alone; |s|, t.t, t.s with t = A(rD s) computed before the test on s; |r| and the
    next iteration's rho = r0.r at the end of the iteration. Every sum is the same sum of the same products, so the
    iterates are the ones pbicgstab computes. The maxIter and rho == 0 tests at the loop head ride on the end-of-
    iteration branch (both leave X and R as they are). The one cost: when the test on s exits, its t was computed
    and not used (one SpMV more per solve that exits there)."""
    tr = x.tr
    Ax = A(x)
    nf = _norm_factor(A, x, b, Ax)
    fl = _floor(A, x, b, nf)
    r = b - Ax
    r0n = np.abs(r).sum() / nf
    END, LOOP, EXIT_S = tr.new_label(), tr.new_label(), tr.new_label()
    X, R = Var(x), Var(r)
    zero = np.zeros_like(x)
    P, V = Var(zero), Var(zero)
    one = _scalar(tr, 1.0)
    RHO_OLD, ALPHA, OMEGA = Var(one), Var(one), Var(one)
    IT, RES = Var(_scalar(tr, 0.0)), Var(r0n)
    if c.minIter <= 0:
        tr.jumpif(_converged(r0n, r0n, c).c[()], END)
    if c.maxIter <= 0:
        tr.jump(END)
    rD = 1.0 / A.d
    r0 = r.copy()
    RHO = Var(r0 @ r)
    tr.jumpif((np.abs(RHO.t) < _vsmall(tr)).c[()], END)
    tr.trips[LOOP] = 5
    tr.label(LOOP)
    rho = RHO.t
    beta = (rho / RHO_OLD.t) * (ALPHA.t / OMEGA.t)
    RHO_OLD.set(rho)
    p = R.t + beta * (P.t - OMEGA.t * V.t)
    P.set(p)
    y = rD * p
    v = A(y)
    V.set(v)
    r0v = r0 @ v
    alpha = _alpha(rho, r0v)
    ALPHA.set(alpha)
    s = R.t - alpha * v
    it = IT.t + 1.0
    IT.set(it)
    z = rD * s
    t = A(z)
    a, q, w = np.abs(s), t * t, t * s
    sa, tt, ts = a.sum(), q.sum(), w.sum()
    res = sa / nf
    RES.set(res)
    gate = (it >= float(c.minIter)) if c.minIter > 0 else None
    done = _converged(res, r0n, c, floor=fl)
    done = done if gate is None else done * gate
    tr.jumpif(done.c[()], EXIT_S)        # converged on s: x += alpha y, r = s, stop
    omega = np.where(tt > 0, ts / tt, 0.0)
    OMEGA.set(omega)
    X.set(X.t + (alpha * y + omega * z))
    R.set(s - omega * t)
    rn = R.t
    a, g = np.abs(rn), r0 * rn
    sa, rho_n = a.sum(), g.sum()
    res = sa / nf
    RES.set(res)
    RHO.set(rho_n)
    done = _converged(res, r0n, c, floor=fl)
    done = done if gate is None else done * gate
    done = done + (it >= float(c.maxIter)) + (np.abs(rho_n) < _vsmall(tr))
    dead = _dead(r0v, tt)
    tr.jumpif((done if dead is None else done + dead).c[()], END)
    tr.jump(LOOP)
    tr.label(EXIT_S)
    X.set(X.t + alpha * y)
    R.set(s)
    tr.label(END)
    x[...] = X.t
    return Perf(r0n, RES.t, IT.t)


def off_matvec_multi(A0, xs):
    """Shared off-diagonal SpMV [N @ x_k for x_k in xs] sharing A0.off and A0.nbr.
    Emits slot-interleaved gathers g_0, ..., g_{m-1} consecutively per ELL slot j, so --dedup 1 streams off[:, j]
    and the gather table once for all components.
    Keeps live scratch in the fused segment at m + 4 tiles and tags slotfold[out] = j for --sliced."""
    m = len(xs)
    nbr = A0.nbr
    off = A0.off
    S = nbr.shape[1]
    if not isinstance(xs[0], T):
        outs = [None] * m
        for j in range(S):
            nb_j = nbr[:, j]
            aj = off[:, j]
            for k in range(m):
                xk = xs[0] if (UBREAK and j == 0 and k == 1 and m >= 2) else xs[k]
                term = aj * xk[nb_j]
                outs[k] = term if j == 0 else (outs[k] + term)
        return outs
    tr = xs[0].tr
    cells = xs[0].space
    dst = tr.arange(nbr.shape[0])
    outs = [None] * m
    for j in range(S):
        nb_j = nbr[:, j]
        gs = []
        for k in range(m):
            xk = xs[0] if (UBREAK and j == 0 and k == 1 and m >= 2) else xs[k]
            gs.append(T(tr, cells, np.array(tr.gather(cells, [(xk.c[()], dst, nb_j)]), object)))
        aj = off[:, j]
        for k in range(m):
            term = aj * gs[k]
            if j == 0:
                outs[k] = term
            else:
                outs[k] = outs[k] + term
                tr.slotfold[outs[k].c[()]] = j
    return outs


def _norm_factor_multi(As, xs, bs, Axs, rs_off=None):
    """OpenFOAM normFactor for m components sharing off-diagonal A0.off: computes rowsum(off) once and groups the
    component sums adjacently so --jointred 1 sends them in two joint cross-core reductions. Bit-exact vs _norm_factor."""
    if rs_off is None:
        rs_off = As[0].rowsum(As[0].off)
    xsums = [x.sum() for x in xs]
    means = [s / float(x.size) for s, x in zip(xsums, xs)]
    ts = [(A.d + rs_off) * mu for A, mu in zip(As, means)]
    da = [np.abs(Ax - t) for Ax, t in zip(Axs, ts)]
    db = [np.abs(b - t) for b, t in zip(bs, ts)]
    sa = [u.sum() for u in da]
    sb = [u.sum() for u in db]
    return [a + b + SMALL for a, b in zip(sa, sb)]


def _norm_factor_r0_multi(As, xs, bs, Axs, rs_off=None):
    """normFactor + initial residuals for m components sharing A0.off, with |Ax-t|, |b-t|, and |b-Ax| sums
    grouped adjacently so --jointred 1 fuses all three into a single cross-core reduction. Bit-exact."""
    if rs_off is None:
        rs_off = As[0].rowsum(As[0].off)
    xsums = [x.sum() for x in xs]
    means = [s / float(x.size) for s, x in zip(xsums, xs)]
    ts = [(A.d + rs_off) * mu for A, mu in zip(As, means)]
    rs = [b - Ax for b, Ax in zip(bs, Axs)]
    da = [np.abs(Ax - t) for Ax, t in zip(Axs, ts)]
    db = [np.abs(b - t) for b, t in zip(bs, ts)]
    ar = [np.abs(r) for r in rs]
    sa = [u.sum() for u in da]
    sb = [u.sum() for u in db]
    sr = [u.sum() for u in ar]
    nfs = [a + b + SMALL for a, b in zip(sa, sb)]
    r0ns = [sr_k / nf_k for sr_k, nf_k in zip(sr, nfs)]
    return nfs, rs, r0ns


def pbicgstab_multi(As, xs, bs, c, split_x=False):
    """Coupled multi-component BiCGStab sharing off-diagonal matrix reads, gather tables, and joint reductions.
    Each component keeps its own scalars, residual norm, and sticky freeze mask (exact np.where, never + 0*dx)
    so it stops at its own exact exit iteration. With split_x=False (bicgstab3), recomputes y_k = rD_k * P_k at
    the X update so y[0..m-1] die before z[0..m-1] are born (only m L1 gather colours needed) while staying 100%
    bitwise equal to sequential pbicgstab; split_x=True (bicgstab3s) updates X += alpha*y before z."""
    m = len(xs)
    tr = xs[0].tr
    vsm = _vsmall(tr)
    Nxs = off_matvec_multi(As[0], xs)
    Axs = [Nxs[k] + As[k].d * xs[k] for k in range(m)]
    nfs = _norm_factor_multi(As, xs, bs, Axs)
    fls = [_floor(As[k], xs[k], bs[k], nfs[k]) for k in range(m)]
    rs = [bs[k] - Axs[k] for k in range(m)]
    r0s = [r.copy() for r in rs]
    abs_rs = [np.abs(r) for r in rs]
    r0rs = [r0 * r for r0, r in zip(r0s, rs)]
    sa0 = [a.sum() for a in abs_rs]
    rho0s = [g.sum() for g in r0rs]
    r0ns = [sa0[k] / nfs[k] for k in range(m)]

    END, LOOP = tr.new_label(), tr.new_label()
    X = [Var(x) for x in xs]
    R = [Var(r) for r in rs]
    P = [Var(0.0 * r) for r in rs]
    V = [Var(0.0 * r) for r in rs]
    RHO = [Var(rho0) for rho0 in rho0s]
    RHO_OLD = [Var(_scalar(tr, 1.0)) for _ in range(m)]
    ALPHA = [Var(_scalar(tr, 1.0)) for _ in range(m)]
    OMEGA = [Var(_scalar(tr, 1.0)) for _ in range(m)]
    IT = [Var(_scalar(tr, 0.0)) for _ in range(m)]
    RES = [Var(r0n) for r0n in r0ns]
    IT_LOOP = Var(_scalar(tr, 0.0))

    done0, all_done0 = [], None
    for k in range(m):
        dk = _converged(r0ns[k], r0ns[k], c) if c.minIter <= 0 else _scalar(tr, 0.0)
        dk = np.maximum(dk, np.abs(rho0s[k]) < vsm)
        done0.append(dk)
        all_done0 = dk if all_done0 is None else all_done0 * dk
    DONE = [Var(dk) for dk in done0]

    tr.jumpif(all_done0.c[()], END)
    if c.maxIter <= 0:
        tr.jump(END)
    rDs = [1.0 / A.d for A in As]
    tr.trips[LOOP] = 10
    tr.label(LOOP)

    act1s, rhos, ys = [], [], []
    for k in range(m):
        act_k = 1.0 - DONE[k].t
        act1s.append(act_k)
        rho_k = RHO[k].t
        rhos.append(rho_k)
        beta_raw = (rho_k / RHO_OLD[k].t) * (ALPHA[k].t / OMEGA[k].t)
        beta_k = np.where(act_k > 0.5, beta_raw, 0.0)
        RHO_OLD[k].set(np.where(act_k > 0.5, rho_k, RHO_OLD[k].t))
        p_k = R[k].t + beta_k * (P[k].t - OMEGA[k].t * V[k].t)
        P[k].set(p_k)
        ys.append(rDs[k] * p_k)

    Nys = off_matvec_multi(As[0], ys)
    vs = [Nys[k] + As[k].d * ys[k] for k in range(m)]
    for k in range(m):
        V[k].set(vs[k])
    r0v_prods = [r0s[k] * vs[k] for k in range(m)]
    r0vs = [g.sum() for g in r0v_prods]   # 1 joint reduction for all m components

    alphas, ss, zs, it_ks = [], [], [], []
    for k in range(m):
        act_k = act1s[k]
        rv_safe = np.where(act_k > 0.5, r0vs[k], 1.0)
        alpha_k = np.where(act_k > 0.5, _alpha(rhos[k], rv_safe), 0.0)
        ALPHA[k].set(np.where(act_k > 0.5, alpha_k, ALPHA[k].t))
        alphas.append(alpha_k)
        s_k = R[k].t - alpha_k * vs[k]
        ss.append(s_k)
        it_k = IT[k].t + act_k
        IT[k].set(it_k)
        it_ks.append(it_k)
        if split_x:
            X[k].set(np.where(act_k > 0.5, X[k].t + alpha_k * ys[k], X[k].t))
        zs.append(rDs[k] * s_k)

    Nzs = off_matvec_multi(As[0], zs)
    # Group per component (|s_k|, t_k.t_k, t_k.s_k) = 3 adjacent sums -> 1 red2 per component, keeping t_k and the
    # products in scratch with 0 DRAM spills for |s|, t*t, t*s (100% bitwise identical to sequential pbicgstab).
    ts, sa_s, tts, tss = [], [], [], []
    for k in range(m):
        tk = Nzs[k] + As[k].d * zs[k]
        ts.append(tk)
        abs_sk = np.abs(ss[k])
        tt_k = tk * tk
        ts_k = tk * ss[k]
        sa_s.append(abs_sk.sum())
        tts.append(tt_k.sum())
        tss.append(ts_k.sum())

    act2s, exit_ss, res_ss, sa_r, rho_ns = [], [], [], [], []
    for k in range(m):
        act_k = act1s[k]
        res_s = sa_s[k] / nfs[k]
        res_ss.append(res_s)
        gate_k = (it_ks[k] >= float(c.minIter)) if c.minIter > 0 else None
        ds = _converged(res_s, r0ns[k], c, floor=fls[k])
        ds = ds if gate_k is None else ds * gate_k
        exit_s = act_k * ds
        act2 = act_k * (1.0 - ds)
        exit_ss.append(exit_s)
        act2s.append(act2)
        omega_raw = np.where(tts[k] > 0.0, tss[k] / tts[k], 0.0)
        OMEGA[k].set(np.where(act2 > 0.5, omega_raw, OMEGA[k].t))
        omega_eff = np.where(act2 > 0.5, omega_raw, 0.0)
        if split_x:
            X[k].set(np.where(act2 > 0.5, X[k].t + omega_eff * zs[k], X[k].t))
        else:
            y_k = rDs[k] * P[k].t   # recompute y_k (identical bits) so ys die before zs -> m L1 colours
            dx_k = np.where(exit_s > 0.5, alphas[k] * y_k, alphas[k] * y_k + omega_eff * zs[k])
            X[k].set(np.where(act_k > 0.5, X[k].t + dx_k, X[k].t))
        rn = np.where(act2 > 0.5, ss[k] - omega_eff * ts[k], ss[k])
        R[k].set(rn)
        # Fold |rn| and r0*rn into one red2 while rn is in scratch (0 DRAM spills for r0*rn).
        abs_rnk = np.abs(rn)
        rho_pk = r0s[k] * rn
        sa_r.append(abs_rnk.sum())
        rho_ns.append(rho_pk.sum())

    all_done = None
    for k in range(m):
        act2 = act2s[k]
        res_r = sa_r[k] / nfs[k]
        RES[k].set(np.where(act2 > 0.5, res_r, np.where(exit_ss[k] > 0.5, res_ss[k], RES[k].t)))
        gate_k = (it_ks[k] >= float(c.minIter)) if c.minIter > 0 else None
        dr = _converged(res_r, r0ns[k], c, floor=fls[k])
        dr = dr if gate_k is None else dr * gate_k
        d_rho = (np.abs(rho_ns[k]) < vsm)
        dead = _dead(r0vs[k], tts[k])
        still_k = act2 * (1.0 - (np.maximum(dr, d_rho) if dead is None else np.maximum(np.maximum(dr, d_rho), dead)))
        done_k = 1.0 - still_k
        DONE[k].set(done_k)
        RHO[k].set(np.where(still_k > 0.5, rho_ns[k], RHO[k].t))
        all_done = done_k if all_done is None else all_done * done_k

    it_l = IT_LOOP.t + 1.0
    IT_LOOP.set(it_l)
    tr.jumpif((all_done + (it_l >= float(c.maxIter))).c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    for k in range(m):
        xs[k][...] = X[k].t
    return [Perf(r0ns[k], RES[k].t, IT[k].t) for k in range(m)]


def smooth_jacobi1(As, xs, bs, c, omega=None, cad=None, out_nx=None):
    """Sequential single-component Jacobi for multi-component U sharing As[0].rowsum(off) once across Ux, Uy, Uz."""
    rs_off = As[0].rowsum(As[0].off)
    return [smooth_jacobi_multi([A], [x], [b], c, omega=omega, cad=cad, rs_off=rs_off, out_nx=out_nx)[0]
            for A, x, b in zip(As, xs, bs)]


def smooth_jacobi_multi(As, xs, bs, c, omega=None, cad=None, rs_off=None, out_nx=None):
    """Coupled multi-component smoothSolver (Jacobi, omega=1.0 undamped default) sharing off-diagonal matrix reads,
    gather tables, and joint reductions. Works for both m=3 (U) and m=1 (k, omega, jacobi1 U).
    Precomputes rD = 1 / A.d once before the loop so every sweep uses FPU mul instead of SFPU div; for m=1
    supports cyclic weights and cadence-first checks, and when out_nx is a list appends A.off @ x_final so callers
    like EllMatrix.H() can reuse the exact off-diagonal matvec computed on the exiting residual check."""
    m = len(xs)
    tr = xs[0].tr
    w_seq = _uomega_seq(UOMEGA if omega is None else omega)
    w = w_seq[0]
    cad = max(1, int(UCAD if cad is None else cad))

    if m == 1:
        A, x, b = As[0], xs[0], bs[0]
        want_nx = out_nx is not None
        cad_first = want_nx or len(w_seq) > 1
        Nx0 = off_matvec_multi(A, [x])[0]
        Ax = Nx0 + A.d * x
        if cad_first:
            nfs, rs, r0ns = _norm_factor_r0_multi([A], [x], [b], [Ax], rs_off=rs_off)
            nf, r0, r0n = nfs[0], rs[0], r0ns[0]
        else:
            nf = _norm_factor_multi([A], [x], [b], [Ax], rs_off=rs_off)[0]
            r0 = b - Ax
            r0n = np.abs(r0).sum() / nf

        END, LOOP_END, LOOP = tr.new_label(), tr.new_label(), tr.new_label()
        CHECK = tr.new_label() if want_nx else None
        OUT = Var(x)
        NX_OUT = Var(Nx0) if want_nx else None
        IT = Var(_scalar(tr, 0.0))
        RES = Var(r0n)

        done0 = _converged(r0n, r0n, c) if c.minIter <= 0 else _scalar(tr, 0.0)
        tr.jumpif(done0.c[()], END)
        if c.maxIter <= 0:
            tr.jump(END)

        rD = 1.0 / A.d
        w_rD = rD if w == 1.0 else (w * rD)
        # First sweep reuses r0 already computed above (zero wasted SpMV; r0 dies before LOOP).
        # X is born here (after done0 -> END) so it stays loop-local and keeps L1 colour 0 alongside --span 3.
        X = Var(x + w_rD * r0)
        IT.set(_scalar(tr, 1.0))
        if c.maxIter <= 1:
            tr.jump(CHECK if want_nx else LOOP_END)

        if not cad_first:
            tr.trips[LOOP] = 20
            tr.label(LOOP)
            Nx = off_matvec_multi(A, [X.t])[0]
            t = b - Nx
            rk = t - A.d * X.t
            abs_r = np.abs(rk)
            if w == 1.0:
                X.set(t * rD)
            else:
                X.set(X.t + w_rD * rk)
            res = abs_r.sum() / nf
            RES.set(res)
            it = IT.t + 1.0
            IT.set(it)
            gate = (it >= float(c.minIter)) if c.minIter > 0 else None
            dk = _converged(res, r0n, c)
            dk = dk if gate is None else dk * gate
            tr.jumpif((dk + (it >= float(c.maxIter))).c[()], LOOP_END)

            for _ in range(cad - 1):
                Nx2 = off_matvec_multi(A, [X.t])[0]
                if w == 1.0:
                    X.set((b - Nx2) * rD)
                else:
                    X.set(X.t + w_rD * ((b - Nx2) - A.d * X.t))
                it2 = IT.t + 1.0
                IT.set(it2)
                tr.jumpif((it2 >= float(c.maxIter)).c[()], LOOP_END)

            tr.jump(LOOP)
            tr.label(LOOP_END)
            OUT.set(X.t)
            tr.label(END)
            xs[0][...] = OUT.t
            return [Perf(r0n, RES.t, IT.t)]

        tr.trips[LOOP] = max(2, 20 // cad)
        tr.label(LOOP)
        for s_idx in range(cad - 1):
            ws = w_seq[(1 + s_idx) % len(w_seq)]
            Nx2 = off_matvec_multi(A, [X.t])[0]
            if ws == 1.0:
                X.set((b - Nx2) * rD)
            else:
                # X + ws * rD * (b - Nx2 - A.d * X) == X + ws * ((b - Nx2) * rD - X): drops A.d DRAM read.
                X.set(X.t + ws * ((b - Nx2) * rD - X.t))
            it2 = IT.t + 1.0
            IT.set(it2)
            tr.jumpif((it2 >= float(c.maxIter)).c[()], CHECK if want_nx else LOOP_END)

        if want_nx:
            tr.label(CHECK)
        Nx = off_matvec_multi(A, [X.t])[0]
        t = b - Nx
        rk = t - A.d * X.t
        abs_r = np.abs(rk)
        res = abs_r.sum() / nf
        RES.set(res)
        gate = (IT.t >= float(c.minIter)) if c.minIter > 0 else None
        dk = _converged(res, r0n, c)
        dk = dk if gate is None else dk * gate
        tr.jumpif((dk + (IT.t >= float(c.maxIter))).c[()], LOOP_END)
        wc = w_seq[cad % len(w_seq)]
        if wc == 1.0:
            X.set(t * rD)
        else:
            X.set(X.t + wc * (rk * rD))
        IT.set(IT.t + 1.0)
        tr.jumpif((IT.t >= float(c.maxIter)).c[()], CHECK if want_nx else LOOP_END)

        tr.jump(LOOP)
        tr.label(LOOP_END)
        OUT.set(X.t)
        if want_nx:
            NX_OUT.set(Nx)
        tr.label(END)
        xs[0][...] = OUT.t
        if want_nx:
            out_nx.append(NX_OUT.t)
        return [Perf(r0n, RES.t, IT.t)]

    Nxs = off_matvec_multi(As[0], xs)
    Axs = [Nxs[k] + As[k].d * xs[k] for k in range(m)]
    nfs = _norm_factor_multi(As, xs, bs, Axs)
    rs = [bs[k] - Axs[k] for k in range(m)]
    abs_rs = [np.abs(r) for r in rs]
    sa0 = [a.sum() for a in abs_rs]
    r0ns = [sa0[k] / nfs[k] for k in range(m)]

    END, LOOP_END, LOOP = tr.new_label(), tr.new_label(), tr.new_label()
    OUT = [Var(x) for x in xs]
    IT = [Var(_scalar(tr, 0.0)) for _ in range(m)]
    RES = [Var(r0n) for r0n in r0ns]

    done0, all_done0 = [], None
    for k in range(m):
        dk = _converged(r0ns[k], r0ns[k], c) if c.minIter <= 0 else _scalar(tr, 0.0)
        done0.append(dk)
        all_done0 = dk if all_done0 is None else all_done0 * dk
    DONE = [Var(dk) for dk in done0]
    tr.jumpif(all_done0.c[()], END)
    if c.maxIter <= 0:
        tr.jump(END)

    rDs = [1.0 / A.d for A in As]
    w_rDs = rDs if w == 1.0 else [w * rD for rD in rDs]
    # First sweep reuses rs already computed above (zero wasted SpMV; rs dies before LOOP).
    # X is born here (after all_done0 -> END) so it stays loop-local and never aliases the outer state
    # register across --span 3 colour-0 copies or the p solve: all m components get L1 colours 0..m-1.
    X = []
    for k in range(m):
        act0 = 1.0 - DONE[k].t
        X.append(Var(np.where(act0 > 0.5, xs[k] + w_rDs[k] * rs[k], xs[k])))
        IT[k].set(IT[k].t + act0)
    IT_LOOP = Var(_scalar(tr, 1.0))

    tr.trips[LOOP] = 20
    tr.label(LOOP)
    Nxs = off_matvec_multi(As[0], [X[k].t for k in range(m)])
    # In-place update fused with residual computation: rk, |rk| partial sum, and X[k] update stay in SFPU
    # scratch (0 DRAM traffic for rk/dx); active components take one contraction step, converged ones stay frozen.
    abs_rs, act1s = [], []
    for k in range(m):
        act_k = 1.0 - DONE[k].t
        act1s.append(act_k)
        rk = (bs[k] - Nxs[k]) - As[k].d * X[k].t
        abs_rs.append(np.abs(rk))
        X[k].set(np.where(act_k > 0.5, X[k].t + w_rDs[k] * rk, X[k].t))
        IT[k].set(IT[k].t + act_k)
    sums = [a.sum() for a in abs_rs]   # 1 joint reduction for all m true residuals

    acts, all_done = [], None
    for k in range(m):
        act_k = act1s[k]
        res_k = sums[k] / nfs[k]
        RES[k].set(np.where(act_k > 0.5, res_k, RES[k].t))
        gate_k = (IT[k].t >= float(c.minIter)) if c.minIter > 0 else None
        dk = _converged(res_k, r0ns[k], c)
        dk = dk if gate_k is None else dk * gate_k
        done_k = np.maximum(DONE[k].t, dk)
        DONE[k].set(done_k)
        acts.append(1.0 - done_k)
        all_done = done_k if all_done is None else all_done * done_k

    it_l = IT_LOOP.t + 1.0
    IT_LOOP.set(it_l)
    tr.jumpif((all_done + (it_l >= float(c.maxIter))).c[()], LOOP_END)

    for _ in range(cad - 1):
        step_ok = (IT_LOOP.t < float(c.maxIter))
        Nxs2 = off_matvec_multi(As[0], [X[k].t for k in range(m)])
        for k in range(m):
            a2 = acts[k] * step_ok
            if w == 1.0:
                x_new = (bs[k] - Nxs2[k]) * rDs[k]
            else:
                rk2 = (bs[k] - Nxs2[k]) - As[k].d * X[k].t
                x_new = X[k].t + w_rDs[k] * rk2
            X[k].set(np.where(a2 > 0.5, x_new, X[k].t))
            IT[k].set(IT[k].t + a2)
        IT_LOOP.set(IT_LOOP.t + step_ok)

    tr.jump(LOOP)
    tr.label(LOOP_END)
    # Write into OUT[k] (initialized to xs[k] before jumpif(END)): on the all_done0 == 1 early exit
    # xs[k] stays intact instead of reading an uninitialized SSA register, while X[0..m-1] remain
    # loop-local and keep L1 colour 0 alongside --span 3.
    for k in range(m):
        OUT[k].set(X[k].t)
    tr.label(END)
    for k in range(m):
        xs[k][...] = OUT[k].t
    return [Perf(r0ns[k], RES[k].t, IT[k].t) for k in range(m)]


def mr_multi(As, xs, bs, c):
    """Coupled multi-component Minimum Residual (GMRES(1) + Jacobi), parameter-free 1-SpMV/it solver.
    Works for both m=3 (U) and m=1 (k, omega, single-component U); z[0..m-1] are the sole SpMV inputs."""
    m = len(xs)
    tr = xs[0].tr
    if m == 1:
        A, x, b = As[0], xs[0], bs[0]
        Nx = off_matvec_multi(A, [x])[0]
        Ax = Nx + A.d * x
        nf = _norm_factor_multi([A], [x], [b], [Ax])[0]
        r0 = b - Ax
        r0n = np.abs(r0).sum() / nf
        END, LOOP = tr.new_label(), tr.new_label()
        X, R = Var(x), Var(r0)
        IT, RES = Var(_scalar(tr, 0.0)), Var(r0n)
        done0 = _converged(r0n, r0n, c) if c.minIter <= 0 else _scalar(tr, 0.0)
        tr.jumpif(done0.c[()], END)
        if c.maxIter <= 0:
            tr.jump(END)
        rD = 1.0 / A.d
        tr.trips[LOOP] = 18
        tr.label(LOOP)
        z = R.t * rD
        Nz = off_matvec_multi(A, [z])[0]
        q = Nz + R.t   # A.d * (R * rD) == R: avoids re-reading A.d and z from DRAM in the q/qq/rq loop
        qq = (q * q).sum()
        rq = (R.t * q).sum()
        alpha = np.where(qq > 0.0, rq / qq, 0.0)
        X.set(X.t + alpha * z)
        rn = R.t - alpha * q
        R.set(rn)
        res = np.abs(rn).sum() / nf
        RES.set(res)
        it = IT.t + 1.0
        IT.set(it)
        gate = (it >= float(c.minIter)) if c.minIter > 0 else None
        dk = _converged(res, r0n, c)
        dk = dk if gate is None else dk * gate
        tr.jumpif((dk + (it >= float(c.maxIter))).c[()], END)
        tr.jump(LOOP)
        tr.label(END)
        xs[0][...] = X.t
        return [Perf(r0n, RES.t, IT.t)]
    Nxs = off_matvec_multi(As[0], xs)
    Axs = [Nxs[k] + As[k].d * xs[k] for k in range(m)]
    nfs = _norm_factor_multi(As, xs, bs, Axs)
    rs = [bs[k] - Axs[k] for k in range(m)]
    abs_rs = [np.abs(r) for r in rs]
    sa0 = [a.sum() for a in abs_rs]
    r0ns = [sa0[k] / nfs[k] for k in range(m)]

    END, LOOP = tr.new_label(), tr.new_label()
    X = [Var(x) for x in xs]
    R = [Var(r) for r in rs]
    IT = [Var(_scalar(tr, 0.0)) for _ in range(m)]
    RES = [Var(r0n) for r0n in r0ns]
    IT_LOOP = Var(_scalar(tr, 0.0))

    done0, all_done0 = [], None
    for k in range(m):
        dk = _converged(r0ns[k], r0ns[k], c) if c.minIter <= 0 else _scalar(tr, 0.0)
        done0.append(dk)
        all_done0 = dk if all_done0 is None else all_done0 * dk
    DONE = [Var(dk) for dk in done0]
    tr.jumpif(all_done0.c[()], END)
    if c.maxIter <= 0:
        tr.jump(END)

    rDs = [1.0 / A.d for A in As]
    tr.trips[LOOP] = 18
    tr.label(LOOP)
    zs = [R[k].t * rDs[k] for k in range(m)]
    Nzs = off_matvec_multi(As[0], zs)
    qs, qqs, rqs = [], [], []
    for k in range(m):
        qk = Nzs[k] + R[k].t   # A.d * (R / A.d) == R: avoids re-reading A.d and z from DRAM
        qs.append(qk)
        qq_k = qk * qk
        rq_k = R[k].t * qk
        qqs.append(qq_k.sum())
        rqs.append(rq_k.sum())   # 1 red2 per component while qk is in scratch (0 DRAM spills for q*q, r*q)

    act1s, r_news, it_ks = [], [], []
    for k in range(m):
        act_k = 1.0 - DONE[k].t
        act1s.append(act_k)
        alpha_k = np.where((act_k > 0.5) * (qqs[k] > 0.0), rqs[k] / qqs[k], 0.0)
        X[k].set(X[k].t + alpha_k * zs[k])
        rn = R[k].t - alpha_k * qs[k]
        R[k].set(rn)
        r_news.append(rn)
        it_k = IT[k].t + act_k
        IT[k].set(it_k)
        it_ks.append(it_k)

    abs_rn = [np.abs(rn) for rn in r_news]
    sa_r = [a.sum() for a in abs_rn]    # 1 joint reduction for all m residual norms

    all_done = None
    for k in range(m):
        act_k = act1s[k]
        res_k = sa_r[k] / nfs[k]
        RES[k].set(np.where(act_k > 0.5, res_k, RES[k].t))
        gate_k = (it_ks[k] >= float(c.minIter)) if c.minIter > 0 else None
        dk = _converged(res_k, r0ns[k], c)
        dk = dk if gate_k is None else dk * gate_k
        done_k = np.maximum(DONE[k].t, dk)
        DONE[k].set(done_k)
        all_done = done_k if all_done is None else all_done * done_k

    it_l = IT_LOOP.t + 1.0
    IT_LOOP.set(it_l)
    tr.jumpif((all_done + (it_l >= float(c.maxIter))).c[()], END)
    tr.jump(LOOP)
    tr.label(END)
    for k in range(m):
        xs[k][...] = X[k].t
    return [Perf(r0ns[k], RES[k].t, IT[k].t) for k in range(m)]


def _rb_color(mesh, ops):
    """Deterministic 2-coloring (0=red, 1=black) maximizing cross-color faces.
    Initializes with octree-snapped Cartesian checkerboard (exact on hex/snappyHexMesh levels and 2D grids)
    then runs 12 vectorized Max-Cut local-flip rounds (reaches ~90% cross-color on HPC_motorbike Small in ~2 s)."""
    n = int(mesh.nCells)
    nf = int(len(mesh.neighbour))
    if n < 2 or nf == 0:
        return np.zeros(n, np.int8)
    own = np.asarray(mesh.owner[:nf], np.int32)
    nbr = np.asarray(mesh.neighbour, np.int32)
    C = np.asarray(mesh.C, np.float64)
    dC = np.linalg.norm(C[own] - C[nbr], axis=1)
    h = np.full(n, np.inf, np.float64)
    np.minimum.at(h, own, dC)
    np.minimum.at(h, nbr, dC)
    med_d = float(np.median(dC)) if len(dC) else 1.0
    h[~np.isfinite(h) | (h <= 0.0)] = max(med_d, 1e-12)
    h0 = max(float(np.median(h)), 1e-12)
    h_snap = h0 * (2.0 ** np.round(np.log2(np.maximum(h, 1e-12) / h0)))
    c0 = C - C.min(axis=0)
    ijk = np.floor(c0 / h_snap[:, None] + 0.25).astype(np.int64)
    col = (ijk.sum(axis=1) & 1).astype(np.int8)
    u = np.concatenate([own, nbr])
    v = np.concatenate([nbr, own])
    idx = np.arange(n, dtype=np.uint64)
    for rnd in range(12):
        same = np.bincount(u, weights=(col[u] == col[v]).astype(np.int32), minlength=n)
        diff = np.bincount(u, weights=(col[u] != col[v]).astype(np.int32), minlength=n)
        hh = (((idx + np.uint64(rnd * 1315423911)) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(62)) & np.uint64(3)
        col[(same > diff) & (hh == (rnd & 3))] ^= 1
    return col


class RBPlan:
    """Static Red-Black 2-color spaces and ELL slot gather tables for smooth_rbgs1."""

    def __init__(self, mesh, ops, cells):
        from .trace import Space
        col = _rb_color(mesh, ops)
        self.red_cells = np.flatnonzero(col == 0).astype(np.int32)
        self.blk_cells = np.flatnonzero(col == 1).astype(np.int32)
        self.n = int(mesh.nCells)
        self.n_r = int(len(self.red_cells))
        self.n_b = int(len(self.blk_cells))
        self.valid = self.n_r > 0 and self.n_b > 0
        if not self.valid:
            return
        self.cells = cells
        self.red_sp = Space("rb_r", self.n_r, cells=self.red_cells)
        self.blk_sp = Space("rb_b", self.n_b, cells=self.blk_cells)
        self.r_ar = np.arange(self.n_r, dtype=np.int32)
        self.b_ar = np.arange(self.n_b, dtype=np.int32)
        pos = np.empty(self.n, np.int32)
        pos[self.red_cells] = self.r_ar
        pos[self.blk_cells] = self.b_ar
        cnbr = np.asarray(ops.cnbr, np.int32)
        mask = np.asarray(ops.e.internal, bool)
        S = cnbr.shape[1]
        self.S = S
        self.r_slots = []
        self.b_slots = []
        nbr_r, mask_r = cnbr[self.red_cells], mask[self.red_cells]
        nbr_b, mask_b = cnbr[self.blk_cells], mask[self.blk_cells]
        for s in range(S):
            m = mask_r[:, s]
            nb = nbr_r[:, s]
            mb = m & (col[nb] == 1)
            mr = m & (col[nb] == 0)
            self.r_slots.append((np.flatnonzero(mb).astype(np.int32), pos[nb[mb]],
                                 np.flatnonzero(mr).astype(np.int32), pos[nb[mr]]))
            m = mask_b[:, s]
            nb = nbr_b[:, s]
            mr = m & (col[nb] == 0)
            mb = m & (col[nb] == 1)
            self.b_slots.append((np.flatnonzero(mr).astype(np.int32), pos[nb[mr]],
                                 np.flatnonzero(mb).astype(np.int32), pos[nb[mb]]))

    def split(self, tr, v):
        vr = T(tr, self.red_sp, np.array(tr.gather(self.red_sp, [(v.c[()], self.r_ar, self.red_cells)]), object))
        vb = T(tr, self.blk_sp, np.array(tr.gather(self.blk_sp, [(v.c[()], self.b_ar, self.blk_cells)]), object))
        return vr, vb

    def merge(self, tr, vr, vb):
        parts = [(vr.c[()], self.red_cells, self.r_ar), (vb.c[()], self.blk_cells, self.b_ar)]
        return T(tr, self.cells, np.array(tr.gather(self.cells, parts), object))

    def split_off(self, tr, A0):
        off_r, off_b = [], []
        for s in range(self.S):
            os_ = A0.off[:, s]
            or_, ob_ = self.split(tr, os_)
            off_r.append(or_)
            off_b.append(ob_)
        rs_r = off_r[0]
        rs_b = off_b[0]
        for s in range(1, self.S):
            rs_r = rs_r + off_r[s]
            rs_b = rs_b + off_b[s]
        return off_r, off_b, rs_r, rs_b

    def matvec_r(self, tr, off_r, x_b, x_r, corrupt=False):
        out = None
        for s in range(self.S):
            dst_b, pos_b, dst_r, pos_r = self.r_slots[s]
            parts = []
            if len(dst_b):
                pb = ((pos_b + 1) % self.n_b).astype(np.int32) if (corrupt and s == 0) else pos_b
                parts.append((x_b.c[()], dst_b, pb))
            if len(dst_r):
                parts.append((x_r.c[()], dst_r, pos_r))
            if not parts:
                continue
            g = T(tr, self.red_sp, np.array(tr.gather(self.red_sp, parts), object))
            term = off_r[s] * g
            out = term if out is None else (out + term)
        return out if out is not None else (0.0 * x_r)

    def matvec_b(self, tr, off_b, x_r, x_b):
        out = None
        for s in range(self.S):
            dst_r, pos_r, dst_b, pos_b = self.b_slots[s]
            parts = []
            if len(dst_r):
                parts.append((x_r.c[()], dst_r, pos_r))
            if len(dst_b):
                parts.append((x_b.c[()], dst_b, pos_b))
            if not parts:
                continue
            g = T(tr, self.blk_sp, np.array(tr.gather(self.blk_sp, parts), object))
            term = off_b[s] * g
            out = term if out is None else (out + term)
        return out if out is not None else (0.0 * x_b)


def smooth_rbgs1(As, xs, bs, c, rb, omega=None, cad=None):
    """Single-component Red-Black Gauss-Seidel (SOR with omega=UOMEGA, default 1.0) over 2-colored spaces rb_r / rb_b.
    Splits A0.off once across all m components (shared for Ux, Uy, Uz), keeps X_r and X_b in half-size L1 slots,
    precomputes rD = 1 / d (zero SFPU divs in loop), runs cad-1 pure RB-GS sweeps per exact true-residual check."""
    if rb is None or not rb.valid:
        return [smooth_jacobi_multi([A], [x], [b], c, omega=omega, cad=cad)[0] for A, x, b in zip(As, xs, bs)]
    tr = xs[0].tr
    w = _uomega_seq(UOMEGA if omega is None else omega)[0]
    cad = max(1, int(UCAD if cad is None else cad))
    off_r, off_b, rs_off_r, rs_off_b = rb.split_off(tr, As[0])
    perfs = []
    for k, (A, x, b) in enumerate(zip(As, xs, bs)):
        corrupt = bool(UBREAK and k == (1 if len(xs) >= 2 else 0))
        x_r, x_b = rb.split(tr, x)
        d_r, d_b = rb.split(tr, A.d)
        b_r, b_b = rb.split(tr, b)

        Nx_r = rb.matvec_r(tr, off_r, x_b, x_r, corrupt=corrupt)
        Nx_b = rb.matvec_b(tr, off_b, x_r, x_b)
        Ax_r = Nx_r + d_r * x_r
        Ax_b = Nx_b + d_b * x_b

        x_mean = (x_r.sum() + x_b.sum()) / float(rb.n)
        t_r0 = (d_r + rs_off_r) * x_mean
        t_b0 = (d_b + rs_off_b) * x_mean
        nf = (np.abs(Ax_r - t_r0).sum() + np.abs(Ax_b - t_b0).sum()
              + np.abs(b_r - t_r0).sum() + np.abs(b_b - t_b0).sum() + SMALL)

        r0_r = b_r - Ax_r
        r0_b = b_b - Ax_b
        r0n = (np.abs(r0_r).sum() + np.abs(r0_b).sum()) / nf

        END, LOOP_END, LOOP = tr.new_label(), tr.new_label(), tr.new_label()
        OUT_r, OUT_b = Var(x_r), Var(x_b)
        IT = Var(_scalar(tr, 0.0))
        RES = Var(r0n)

        done0 = _converged(r0n, r0n, c) if c.minIter <= 0 else _scalar(tr, 0.0)
        tr.jumpif(done0.c[()], END)
        if c.maxIter <= 0:
            tr.jump(END)

        rD_r = 1.0 / d_r
        rD_b = 1.0 / d_b
        w_rD_r = rD_r if w == 1.0 else (w * rD_r)
        w_rD_b = rD_b if w == 1.0 else (w * rD_b)

        # Sweep 1: reuse r0_r for Red update, then immediately update Black with fresh X_r.
        X_r = Var(x_r + w_rD_r * r0_r)
        Nx_b1 = rb.matvec_b(tr, off_b, X_r.t, x_b)
        if w == 1.0:
            X_b = Var((b_b - Nx_b1) * rD_b)
        else:
            X_b = Var(x_b + w_rD_b * ((b_b - Nx_b1) - d_b * x_b))
        IT.set(_scalar(tr, 1.0))
        if c.maxIter <= 1:
            tr.jump(LOOP_END)

        tr.trips[LOOP] = 10
        tr.label(LOOP)
        for _ in range(cad - 1):
            Nx_r2 = rb.matvec_r(tr, off_r, X_b.t, X_r.t, corrupt=corrupt)
            if w == 1.0:
                X_r.set((b_r - Nx_r2) * rD_r)
            else:
                X_r.set(X_r.t + w_rD_r * ((b_r - Nx_r2) - d_r * X_r.t))
            Nx_b2 = rb.matvec_b(tr, off_b, X_r.t, X_b.t)
            if w == 1.0:
                X_b.set((b_b - Nx_b2) * rD_b)
            else:
                X_b.set(X_b.t + w_rD_b * ((b_b - Nx_b2) - d_b * X_b.t))
            it2 = IT.t + 1.0
            IT.set(it2)
            tr.jumpif((it2 >= float(c.maxIter)).c[()], LOOP_END)

        # Exact true-residual check on (X_r.t, X_b.t) + contracting update (zero wasted SpMV).
        Nx_rc = rb.matvec_r(tr, off_r, X_b.t, X_r.t, corrupt=corrupt)
        tr_c = b_r - Nx_rc
        rk_r = tr_c - d_r * X_r.t
        abs_rr = np.abs(rk_r)
        xr_new = (tr_c * rD_r) if w == 1.0 else (X_r.t + w_rD_r * rk_r)
        sa_r = abs_rr.sum()

        Nx_bc = rb.matvec_b(tr, off_b, X_r.t, X_b.t)
        tb_c = b_b - Nx_bc
        rk_b = tb_c - d_b * X_b.t
        abs_rb = np.abs(rk_b)
        X_r.set(xr_new)
        if w == 1.0:
            X_b.set(tb_c * rD_b)
        else:
            X_b.set(X_b.t + w_rD_b * rk_b)
        sa_b = abs_rb.sum()

        res = (sa_r + sa_b) / nf
        RES.set(res)
        it = IT.t + 1.0
        IT.set(it)
        gate = (it >= float(c.minIter)) if c.minIter > 0 else None
        dk = _converged(res, r0n, c)
        dk = dk if gate is None else dk * gate
        tr.jumpif((dk + (it >= float(c.maxIter))).c[()], LOOP_END)
        tr.jump(LOOP)

        tr.label(LOOP_END)
        OUT_r.set(X_r.t)
        OUT_b.set(X_b.t)
        tr.label(END)
        x[...] = rb.merge(tr, OUT_r.t, OUT_b.t)
        perfs.append(Perf(r0n, RES.t, IT.t))
    return perfs

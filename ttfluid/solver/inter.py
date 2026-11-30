"""Two incompressible phases with a free surface: OpenFOAM's interFoam (volume of fluid, MULES).

A time step moves the phase fraction alpha with the old flux (an implicit upwind predictor, then the higher-order and
interface-compression flux added under the MULES limiter, which keeps alpha between 0 and 1), builds the mixture
density and viscosity from it, and runs PISO on p_rgh = p - rho g.h with the buoyancy and surface-tension fluxes on
the faces. The time step itself is PimpleFoam's: this file supplies what goes into it (the alpha transport before
the momentum equation, the mixture's momentum matrix, the p_rgh corrector).
"""

import numpy as np

from . import fvc, fvm, linsolve, supported
from .fields import FixedGradient, VolField
from .mesh import NO_BC, Mesh
from .ops import EllOps, FaceOps, Surf
from .pimple import PimpleFoam, field_averages
from .simple import Case, _dev2T, _lookup, _scalar, turbulence_model

SMALL, ROOTVSMALL = 1e-15, 1e-150


def _calculated(mesh, name, internal, patches):
    """A cell field with given patch values (OpenFOAM's calculated patches)."""
    f = VolField(name, mesh, np.zeros(mesh.nCells), {p.name: {"type": "calculated"} for p in mesh.patches
                                                     if p.type not in NO_BC})
    f.internal = internal            # assigned, not converted: on the device program these are traced arrays
    for k, b in f.bc.items():
        b.value = patches[k]
    return f


def van_leer(r):
    return (r + np.abs(r)) / (1.0 + np.abs(r))


def mules_limit(mesh, rDeltaT, psi, phi_b, corr, n_iter, psi_max=1.0, psi_min=0.0):
    """MULES::limiterCorr with rho 1 and no sources: lambda per face (internal, {patch}) such that adding
    lambda * corr to the bounded flux keeps psi between the extrema of each cell's neighbours, clipped to
    [psi_min, psi_max]. corr: Surf of the flux correction, phi_b: {patch: the full flux}, both outward positive."""
    nInt = mesh.nInternalFaces
    o, n = mesh.owner[:nInt], mesh.neighbour
    x, c = psi.internal, corr.i
    mx, mn = np.full(mesh.nCells, psi_min), np.full(mesh.nCells, psi_max)
    np.maximum.at(mx, o, x[n]); np.maximum.at(mx, n, x[o])
    np.minimum.at(mn, o, x[n]); np.minimum.at(mn, n, x[o])
    pos = c > 0
    sum_p, msum_m = np.zeros(mesh.nCells), np.zeros(mesh.nCells)       # sum of the outflows, minus sum of the inflows
    np.add.at(sum_p, o, np.where(pos, c, 0.0)); np.add.at(msum_m, n, np.where(pos, c, 0.0))
    np.add.at(msum_m, o, np.where(pos, 0.0, -c)); np.add.at(sum_p, n, np.where(pos, 0.0, -c))
    for k, b in psi.bc.items():
        fc, cb = b.patch.faceCells, corr.b[k]
        if b.fixes_value:
            np.maximum.at(mx, fc, b.value); np.minimum.at(mn, fc, b.value)
        np.add.at(sum_p, fc, np.where(cb > 0, cb, 0.0)); np.add.at(msum_m, fc, np.where(cb > 0, 0.0, -cb))
    mx, mn = np.minimum(mx, psi_max), np.maximum(mn, psi_min)
    room_up = mesh.V * (rDeltaT * mx - x * rDeltaT)        # what a cell may still gain, and lose
    room_down = mesh.V * (x * rDeltaT - rDeltaT * mn)
    lam, lam_b = np.ones(nInt), {k: np.ones(b.patch.size) for k, b in psi.bc.items()}
    for _ in range(n_iter):
        lc = lam * c
        slp, mslm = np.zeros(mesh.nCells), np.zeros(mesh.nCells)
        np.add.at(slp, o, np.where(lc > 0, lc, 0.0)); np.add.at(mslm, n, np.where(lc > 0, lc, 0.0))
        np.add.at(mslm, o, np.where(lc > 0, 0.0, -lc)); np.add.at(slp, n, np.where(lc > 0, 0.0, -lc))
        for k, b in psi.bc.items():
            lcb = lam_b[k] * corr.b[k]
            np.add.at(slp, b.patch.faceCells, np.where(lcb > 0, lcb, 0.0))
            np.add.at(mslm, b.patch.faceCells, np.where(lcb > 0, 0.0, -lcb))
        lam_m = np.clip((slp + room_up) / (msum_m + ROOTVSMALL), 0.0, 1.0)      # limits a cell's inflows
        lam_p = np.clip((mslm + room_down) / (sum_p + ROOTVSMALL), 0.0, 1.0)    # limits a cell's outflows
        lam = np.minimum(lam, np.where(pos, np.minimum(lam_p[o], lam_m[n]), np.minimum(lam_m[o], lam_p[n])))
        for k, b in psi.bc.items():      # a patch face is limited only where the flux leaves
            fc, cb = b.patch.faceCells, corr.b[k]
            out = (phi_b[k] + cb) > SMALL * SMALL
            lam_b[k] = np.where(out, np.minimum(lam_b[k], np.where(cb > 0, lam_p[fc], lam_m[fc])), lam_b[k])
    return Surf(lam, lam_b)


def mules_limit_ell(ops, rDeltaT, x, xb, fixes, phi_s, corr, n_iter, psi_max=1.0, psi_min=0.0):
    """mules_limit on the cell-centric backend: the form the device runs. Every per-slot array is (nCells, S) and
    outward positive from the row's cell. x: cell values, xb: {patch: values}, fixes: {patch: whether it fixes the
    value}, phi_s: the full flux (read on patch slots only), corr: the flux correction. One gather of psi, then two
    gathers per limiter iteration (the other cell's lambda+ and lambda-); the rest is per-slot arithmetic and row
    folds. Both sides of a face take the same minimum, so lambda is one value per face."""
    e = ops.e
    tiny = ROOTVSMALL if ops.dtype == np.float64 else 1e-18       # OpenFOAM's ROOTVSMALL at each precision
    fixed = e.boundary & (ops.bslots({k: np.full(e.ghost[k].stop - e.ghost[k].start, float(v)) for k, v in fixes.items()},
                                     ops.V) > 0)
    xo = np.where(e.internal, ops.nb(x), ops.bslots(xb, x))
    seen = e.internal | fixed
    mx = np.minimum(ops.rowmax(np.where(seen, xo, psi_min), x * 0 + psi_min), psi_max)
    mn = np.maximum(ops.rowmin(np.where(seen, xo, psi_max), x * 0 + psi_max), psi_min)
    c = np.where(e.mask, corr, 0.0)
    pos = np.where(e.side > 0, c > 0, c >= 0)     # a zero correction counts as the owner's inflow, from both sides
    sum_p, msum_m = ops.rowsum(np.where(pos, c, 0.0)), ops.rowsum(np.where(pos, 0.0, -c))
    room_up = ops.V * (rDeltaT * mx - x * rDeltaT)        # what a cell may still gain, and lose
    room_down = ops.V * (x * rDeltaT - rDeltaT * mn)
    leaves = (phi_s + c) > SMALL * SMALL          # a patch face is limited only where the flux leaves
    unit = lambda v: np.minimum(np.maximum(v, 0.0), 1.0)
    lam = c * 0 + 1.0
    for _ in range(n_iter):
        lc = lam * c
        slp, mslm = ops.rowsum(np.where(lc > 0, lc, 0.0)), ops.rowsum(np.where(lc > 0, 0.0, -lc))
        lam_m = unit((slp + room_up) / (msum_m + tiny))          # limits a cell's inflows
        lam_p = unit((mslm + room_down) / (sum_p + tiny))        # limits a cell's outflows
        mine = np.where(pos, lam_p[:, None], lam_m[:, None])                      # my outflow, or my inflow
        theirs = np.where(pos, ops.nb(lam_m), ops.nb(lam_p))                      # is the other cell's inflow, outflow
        lam = np.where(e.internal, np.minimum(lam, np.minimum(mine, theirs)),
                       np.where(e.boundary, np.where(leaves, np.minimum(lam, mine), lam), lam))
    return lam


def smooth(ops, r, coeff, sweeps=None, tol=0.01):
    """fvc::smooth: r raised until no cell is below a neighbour's value / (1 + coeff), as OpenFOAM's wave does it: a
    cell takes its largest neighbour / (1 + coeff) only when that is more than `tol` above its own value
    (FaceCellWave's propagation tolerance, 1 %). One sweep is a gather, a divide, a row maximum and a select, and
    the sweeps stop when one raises no cell (in the device program a loop with that exit). Returns (field, sweeps
    that changed a cell). tol = 0 is the fixed point itself, up to a few percent above OpenFOAM's field."""
    ratio, n = 1.0 + coeff, 0
    if sweeps is None and hasattr(r, "tr"):      # traced (device program): a loop that ends when no cell is raised
        from ttfluid.resident.krylov import Var
        tr = r.tr
        END, LOOP = tr.new_label(), tr.new_label()
        R = Var(r)
        tr.trips[LOOP] = 150
        tr.label(LOOP)
        r = R.t
        cand = ops.rowmax(np.where(ops.e.internal, ops.nb(r) / ratio, 0.0), 0.0 * r)
        up = cand > (1.0 + tol) * r
        R.set(np.where(up, cand, r))
        tr.jumpif(((up * 1.0).sum() < 0.5).c[()], END)
        tr.jump(LOOP)
        tr.label(END)
        return R.t, None
    while sweeps is None or n < sweeps:
        if ops.name == "face":
            m = ops.mesh
            o, nb = m.owner[:m.nInternalFaces], m.neighbour
            cand = np.zeros_like(r)
            np.maximum.at(cand, o, r[nb] / ratio); np.maximum.at(cand, nb, r[o] / ratio)
        else:
            cand = ops.rowmax(np.where(ops.e.internal, ops.nb(r) / ratio, 0.0), 0.0 * r)
        new = np.where(cand > (1.0 + tol) * r, cand, r)
        if sweeps is None and (new == r).all():
            break
        r, n = new, n + 1
    return r, n


def smooth_wave(mesh, r, coeff, tol=0.01):
    """fvc::smooth as serial OpenFOAM runs it, face by face (FaceCellWave over smoothData): faces hold values too, a
    face or a cell takes a new value only when it is more than `tol` above what it holds, and the faces and cells
    of a level are visited in list order. A host-side reference of `smooth` (whose sweeps take the row maximum and
    so end up to a few tolerances away): a Python loop, not for the solver's loop."""
    nI, own, nei = mesh.nInternalFaces, mesh.owner.tolist(), mesh.neighbour.tolist()
    ratio, up = 1.0 + coeff, 1.0 + tol
    cells = [[] for _ in range(mesh.nCells)]     # primitiveMesh::calcCells: the faces a cell owns, then its others
    for f, c in enumerate(own):
        cells[c].append(f)
    for f, c in enumerate(nei):
        cells[c].append(f)
    cv, fv = np.asarray(r, float).tolist(), [None] * len(own)
    o, n = np.asarray(r, float)[mesh.owner[:nI]], np.asarray(r, float)[mesh.neighbour]
    faces = np.nonzero((o > ratio * n) | (n > ratio * o))[0].tolist()
    for f in faces:
        fv[f] = max(cv[own[f]], cv[nei[f]])
    marked = set(faces)
    while faces:
        changed, seen = [], set()
        for f in faces:
            v = fv[f]
            for c in ((own[f], nei[f]) if f < nI else (own[f],)):
                if cv[c] != v and (cv[c] < 1e-300 or v > up * ratio * cv[c]):
                    cv[c] = v / ratio
                    if c not in seen:
                        seen.add(c); changed.append(c)
        faces, marked = [], set()
        for c in changed:
            v = cv[c]
            for f in cells[c]:
                if fv[f] is None or (fv[f] != v and (fv[f] < 1e-300 or v > up * fv[f])):
                    fv[f] = v
                    if f not in marked:
                        marked.add(f); faces.append(f)
    return np.asarray(cv, dtype=np.asarray(r).dtype)


class InterFoam(PimpleFoam):
    """interFoam, laminar, static mesh, on the face backend or the cell-centric one (backend="ell")."""

    application, algorithm, ddt, nOuter, turb = "interFoam", "PIMPLE", "Euler", 1, None
    limit, compress, smoothing = True, True, True          # the failing arms switch these off
    n_smooth = None                       # a fixed number of smoothing sweeps (a control); None: until nothing changes

    def __init__(self, case, start="0", log=print, backend="face", dtype=np.float64, ell_order="face", chunk=1 << 16,
                 merge_patches=True, host_solver=None):
        self.case = c = Case(case)
        supported.check(c.path)
        self.mesh = m = Mesh(case)
        self.ops = ops = EllOps(m, dtype, ell_order, chunk=chunk) if backend == "ell" else FaceOps(m, dtype)
        if host_solver is not None:      # as SimpleFoam: pyamg CG for the symmetric solves, CSR BiCGStab otherwise
            assert host_solver == "amg" and backend == "ell", (host_solver, backend)
            ops.krylov = linsolve.host_krylov
        self.log = log
        t0 = c.path / start
        self.U = VolField.read(m, t0 / "U")
        self.p = self.p_rgh = VolField.read(m, t0 / "p_rgh", registry={"fixedFluxPressure": FixedGradient})
        ph = [x for x in c.transport["phases"] if x not in ("(", ")")]
        self.alpha = VolField.read(m, t0 / f"alpha.{ph[0]}")
        self.U.name, self.p_rgh.name, self.alpha.name = "U", "p_rgh", f"alpha.{ph[0]}"
        self.rho1, self.rho2 = (_scalar(c.transport[p]["rho"]) for p in ph)
        self.nu1, self.nu2 = (_scalar(c.transport[p]["nu"]) for p in ph)
        self.sigma = _scalar(c.transport["sigma"])
        from .foamio import read_dict, read_field
        g = read_dict(c.path / "constant/g")["value"]
        self.g = np.array([float(x) for x in g if x not in ("(", ")")])
        # gh = g.x - ghRef: constant/hRef moves the level at which p_rgh is p (readhRef.H, gh.H)
        hRef = _scalar(read_dict(c.path / "constant/hRef")["value"]) if (c.path / "constant/hRef").exists() else 0.0
        gmag = np.linalg.norm(self.g)
        ghRef = float(self.g @ np.abs(self.g)) / gmag * hRef if gmag > SMALL else 0.0
        self.ghRef = ghRef
        self.gh = m.C @ self.g - ghRef
        self.ghf = ops.face_scalar((m.Cf @ self.g)[:m.nInternalFaces] - ghRef,
                                   {p.name: p.Cf @ self.g - ghRef for p in m.patches if p.type not in NO_BC})
        if (t0 / "phi").exists():
            d = read_field(t0 / "phi")
            pv = {k: np.broadcast_to(np.asarray(e["value"], float), (m.patch[k].size,)).copy()
                  for k, e in d["boundary"].items() if "value" in e}
            self.phi = ops.surface(d["internal"], pv)
        else:
            self.phi = ops.flux(self.U.internal, fvc.boundary_values(self.U))
        for f in (self.U, self.p_rgh, self.alpha):
            f.flux = lambda name: self.ops.patch_flux(self.phi, name)
        self.p_rgh.velocity = self.U
        self.p_rgh.density = lambda name: self.rho.bc[name].value     # totalPressure
        self.U.phase = self.alpha                                     # outletPhaseMeanVelocity
        a = _lookup(c.solution["solvers"], self.alpha.name)
        self.nAlphaCorr, self.nLimiterIter = int(_scalar(a["nAlphaCorr"])), int(_scalar(a.get("nLimiterIter"), 3))
        self.cAlpha = _scalar(a["cAlpha"])
        # alphaApplyPrevCorr: a step starts by adding the last step's whole flux correction back under the limiter
        self.prev_corr = str(a.get("alphaApplyPrevCorr", ["no"])[0]) in ("yes", "true", "on")
        self.corr0 = None
        alg = c.solution["PIMPLE"]
        self.nCorr = int(_scalar(alg.get("nCorrectors"), 1))
        self.momentumPredictor = alg.get("momentumPredictor", ["yes"])[0] in ("yes", "true", "on")
        self.deltaT = _scalar(c.control["deltaT"])
        ctl = c.control
        self.adjust = str(ctl.get("adjustTimeStep", ["no"])[0]) in ("yes", "true", "on")
        self.maxCo, self.maxAlphaCo = _scalar(ctl.get("maxCo"), 1.0), _scalar(ctl.get("maxAlphaCo"), 1.0)
        self.maxDeltaT = _scalar(ctl.get("maxDeltaT"), 1e15)
        # writeControl adjustable: the step is stretched or cut so that a whole number of steps ends on a write time
        self.write_interval = (_scalar(ctl["writeInterval"]) if ctl.get("writeControl", [""])[0] == "adjustable"
                               else None)
        self.t_start, self.write_index = _scalar(ctl.get("startTime"), 0.0), 0
        # localEuler: every cell advances by its own time step, 1 / rDeltaT (VoF/setRDeltaT.H; defaults as there)
        self.lts = c.schemes["ddtSchemes"]["default"][0] == "localEuler"
        if self.lts:
            self.maxCo, self.maxAlphaCo = _scalar(alg.get("maxCo"), 0.9), _scalar(alg.get("maxAlphaCo"), 0.2)
            self.maxDeltaT = _scalar(alg.get("maxDeltaT"), 1e15)
            self.smoothing_coeff = _scalar(alg.get("rDeltaTSmoothingCoeff"), 0.1)
            self.damping_coeff = _scalar(alg.get("rDeltaTDampingCoeff"), 1.0)
            self.alphaSpread = _scalar(alg.get("alphaSpreadMin"), 0.01), _scalar(alg.get("alphaSpreadMax"), 0.99)
            self.adjust = False
            self.rDeltaT = (np.asarray(read_field(t0 / "rDeltaT")["internal"], float) * np.ones(m.nCells)
                            if (t0 / "rDeltaT").exists() else np.ones(m.nCells)).astype(dtype)
        self.deltaN = 1e-8 / np.cbrt(m.V.mean())
        self.time, self.t = 0, _scalar(c.control.get("startTime"), 0.0)
        self.averages, self.means, self.averaged_time = field_averages(c.control, known=("U",)), {}, 0.0
        # incompressibleInterPhaseTransportModel without twoPhaseTransport: an incompressible model on the volume
        # flux with the mixture's nu as a field; only the momentum stress carries rho
        model = turbulence_model(c.path)
        if model != "laminar":
            from .turbulence import MODELS
            M = MODELS[model]
            for name in M.solves:
                v = supported.lookup(c.schemes.get("gradSchemes", {}), f"grad({name})") or ["Gauss"]
                if v[0] == "cellLimited":
                    ops.grad_limit[name] = float(v[-1])
                limited = supported.lu_limited(c.schemes, name) if backend == "ell" else None
                if limited is not None:
                    ops.lu_limit[name] = limited
            self.turb = M(m, self.U, self._nu, c.path, time=start, ops=ops,
                          relax={n: c.relax(n) for n in M.solves},
                          div={n: c.div_scheme(f"div(phi,{n})") for n in M.solves})
            self.turb.validate(dtype)
            for f in self.turb.fields():
                f.flux = lambda name: self.ops.patch_flux(self.phi, name)
        self.mixture()
        self.rho, self.mu = self._props()
        self.rhoPhi = ops.interp(self.rho.internal, {k: b.value for k, b in self.rho.bc.items()}) * self.phi
        if self.correct_phi:
            self._correct_phi()

    correct_phi = True

    def _correct_phi(self):
        """initCorrectPhi.H, after createFields (so rhoPhi keeps the flux as read): CorrectPhi makes the starting flux
        solenoidal, laplacian(pcorr) = div(phi) with pcorr fixed at zero where p_rgh fixes its value, then
        phi -= the flux of pcorr. A flux read from a time directory moves by rounding; one built from U (no phi
        file, a tutorial's start) is not solenoidal before this and alpha would not stay bounded on it."""
        ops, m, p = self.ops, self.mesh, self.p_rgh
        if not any(b.fixes_value for b in p.bc.values()):
            raise NotImplementedError("interFoam without a patch that fixes p_rgh (CorrectPhi's adjustPhi and reference)")
        entries = {k: {"type": "fixedValue", "value": 0.0} if b.fixes_value else {"type": "zeroGradient"}
                   for k, b in p.bc.items()}
        pcorr = VolField("pcorr", m, np.zeros(m.nCells, self.phi.dtype if hasattr(self.phi, "dtype") else float), entries)
        eq = ops.laplacian(ops.interp(np.ones(m.nCells)), pcorr)
        eq.source += m.V * ops.surface_integrate(self.phi)
        eq.solve(self.case.solver_controls("pcorrFinal"), symmetric=True)
        self.phi = self.phi - eq.flux()

    def fields(self):
        return [self.U, self.p_rgh, self.alpha] + (self.turb.fields() if self.turb is not None else [])

    def forces(self, patches, CofR=(0.0, 0.0, 0.0)):
        """The forces function object on `patches`: p = p_rgh + rho gh on the patch, and the stress rho (nu + nut)
        dev2(grad U) with the mixture's density and viscosity there. Returns forces.forces' sums (Fp, Fv, Mp, Mv)."""
        from types import SimpleNamespace as NS
        from .forces import forces
        m = self.mesh
        rho = {k: self.rho.bc[k].value for k in patches}
        p = NS(bc={k: NS(value=self.p_rgh.bc[k].value + rho[k] * (m.patch[k].Cf @ self.g - self.ghRef)) for k in patches})
        nut = {k: self.turb.nut.bc[k].value if self.turb is not None else np.zeros(m.patch[k].size) for k in patches}
        return forces(m, p, self.U, nut, {k: self._nu(k) for k in patches}, patches, CofR, rho=rho)

    def force_hook(self, func="forces"):
        """`step_hook` for the controlDict's forces function `func`: the x, y, z pressure and viscous force on its
        patches after each step (history keys Fpx .. Fvz), OpenFOAM's force.dat row of that step. Per face they are
        linear in the patch values of p_rgh, rho and grad(U): Sf_e (p_rgh + rho gh) and -rho nuEff M_e : grad U with
        the constant M_e = Sf e^T + e Sf^T - 2/3 Sf_e I, so the device program carries them as sums over a patch."""
        m, dt = self.mesh, self.ops.dtype
        fd = self.case.control["functions"][func]
        names = [n for n in fd["patches"] if n not in ("(", ")")]
        w = {}
        for n in names:
            q = m.patch[n]
            gh = (q.Cf @ self.g - self.ghRef).astype(dt)
            for i, e in enumerate(np.eye(3)):
                a = q.Sf @ e
                M = q.Sf[:, :, None] * e[None, None, :]
                M = M + np.swapaxes(M, 1, 2) - (2.0 / 3.0) * a[:, None, None] * np.eye(3)
                w[n, i] = (a.astype(dt), (a * gh).astype(dt), M.astype(dt))

        def hook():
            _, gUb = self.ops.grad(self.U)
            out = {}
            for i, c in enumerate("xyz"):
                fp = fv = None
                for n in names:
                    a, agh, M = w[n, i]
                    rho, g = self.rho.bc[n].value, gUb[n]
                    nuEff = self._nu(n) + (self.turb.nut.bc[n].value if self.turb is not None else 0.0)
                    v = None
                    for r in range(3):
                        for s in range(3):
                            t = M[:, r, s] * g[:, r, s]
                            v = t if v is None else v + t
                    p, s = (self.p_rgh.bc[n].value * a + rho * agh).sum(), (-(rho * nuEff) * v).sum()
                    fp, fv = (p, s) if fp is None else (fp + p, fv + s)
                out["Fp" + c], out["Fv" + c] = fp, fv
            return out
        return hook

    # ---- the mixture -----------------------------------------------------------------------------------------
    def _alpha_b(self):
        return {k: b.value for k, b in self.alpha.bc.items()}

    def mixture(self):
        """The interface of the current alpha: nHatf = Sf . interpolate(grad alpha) / (|.| + deltaN), curvature
        K = -div(nHatf)."""
        g, gb = self.ops.grad(self.alpha)
        self.nHatf = self.ops.unit_flux(g, gb, self.deltaN)
        self.K = -self.ops.surface_integrate(self.nHatf)

    def _nu_of(self, x):
        """mixture.nu() of a phase fraction: mu / rho of the fraction clipped to [0, 1]."""
        x = np.minimum(np.maximum(x, 0.0), 1.0)
        return (x * self.rho1 * self.nu1 + (1.0 - x) * self.rho2 * self.nu2) / (x * self.rho1 + (1.0 - x) * self.rho2)

    def _nu(self, patch=None):
        """The laminar viscosity the turbulence model reads: in the cells, or on a patch."""
        return self._nu_of(self.alpha.internal if patch is None else self.alpha.bc[patch].value)

    def _props(self):
        """(rho, mu) as calculated fields of the current alpha."""
        a, ab = self.alpha.internal, self._alpha_b()
        rho = lambda x: x * self.rho1 + (1.0 - x) * self.rho2
        mu = lambda x: self._nu_of(x) * rho(x)
        return (_calculated(self.mesh, "rho", rho(a), {k: rho(v) for k, v in ab.items()}),
                _calculated(self.mesh, "mu", mu(a), {k: mu(v) for k, v in ab.items()}))

    # ---- alpha -------------------------------------------------------------------------------------------------
    def _limit(self, rDeltaT, un, corr):
        """The MULES lambda of a flux correction, in the backend's own form (face loop, or cell-centric slots)."""
        ops, a = self.ops, self.alpha
        if ops.name == "face":
            return mules_limit(self.mesh, rDeltaT, a, un.b, corr, self.nLimiterIter)
        return mules_limit_ell(ops, rDeltaT, a.internal, {k: b.value for k, b in a.bc.items()},
                               {k: b.fixes_value for k, b in a.bc.items()}, un, corr, self.nLimiterIter)

    def alpha_step(self, rDeltaT):
        """alphaEqn.H with MULESCorr: returns the alpha flux of the step. Runs on either backend."""
        ops, a, phi = self.ops, self.alpha, self.phi
        with np.errstate(invalid="ignore", divide="ignore"):      # the padding slots of a row have no area
            phic = ops.interior(self.cAlpha * abs(phi / ops.magSf))
        # implicit upwind predictor: ddt(alpha) + div(phi, alpha) = 0
        M = ops.ddt(a, rDeltaT, a.internal.copy())
        M += ops.div(phi, a, "upwind", bounded=False)
        M.solve(self.case.solver_controls(a.name))
        aphi = upwind = ops.scheme_flux(phi, a, None)       # the matrix's flux: phi times the upwind value of the new alpha

        def correct(base, dphi):
            """MULES::correct: alpha moved by the limited part of a flux correction, which is returned."""
            dphi = dphi * (self._limit(rDeltaT, base, dphi) if self.limit else 1.0)
            a.internal = (a.internal * rDeltaT - ops.surface_integrate(dphi)) / rDeltaT
            a.correct_bc()
            return dphi

        if self.prev_corr and self.corr0 is not None:
            aphi = aphi + correct(aphi, self.corr0)
        self.mixture()
        for corr in range(self.nAlphaCorr):
            un = ops.scheme_flux(phi, a, van_leer)
            if self.compress:       # phir alpha (1 - alpha) on the faces, phir = phic nHatf
                lin = ops.interp(a.internal)
                un = un + ops.interior(phic * self.nHatf * (lin * -1.0 + 1.0) * lin)
            a10 = a.internal.copy()
            dphi = correct(un, un - aphi)
            if corr == 0:
                aphi = aphi + dphi
            else:               # every corrector after the first is under-relaxed by a half
                a.internal = 0.5 * a.internal + 0.5 * a10
                # an assignment, not an evaluation: a mixed patch that is not assignable keeps its value
                held = {k: b.value for k, b in a.bc.items() if not b.assignable}
                a.correct_bc()
                for k, v in held.items():
                    a.bc[k].value = v
                aphi = aphi + 0.5 * dphi
            self.mixture()
        if self.prev_corr:
            self.corr0 = aphi - upwind
        return aphi

    # ---- the time step -----------------------------------------------------------------------------------------
    def courant(self):
        """(Co, interface Co) of the current flux: 0.5 max(sum over a cell's faces of |phi| / V) deltaT, the second
        over the cells with 0.01 <= alpha <= 0.99 (CourantNo.H, alphaCourantNo.H)."""
        s = self.ops.sum_mag(self.phi) / self.mesh.V
        a = self.alpha.internal
        near = (a >= 0.01) & (a <= 0.99)
        return 0.5 * s.max() * self.deltaT, 0.5 * (near * s).max() * self.deltaT

    damp_w = None

    def state_holders(self):
        """What the device program carries from step to step beside the fields and phi: under localEuler the mass flux
        of the last step and its time-scale field (setRDeltaT reads both), with alphaApplyPrevCorr the last step's
        flux correction. That one is zero before the first step: MULES::correct of a zero correction moves nothing."""
        out = []
        if self.lts:
            out += [("rhoPhi", lambda: self.rhoPhi, lambda v: setattr(self, "rhoPhi", v), None),
                    ("rDeltaT", lambda: self.rDeltaT, lambda v: setattr(self, "rDeltaT", v), None)]
        if self.prev_corr:
            if self.corr0 is None:
                self.corr0 = 0.0 * self.phi
            out.append(("alphaPhiCorr0", lambda: self.corr0, lambda v: setattr(self, "corr0", v), None))
        return out

    def time_scale(self):
        """setRDeltaT.H under localEuler: each cell's 1 / deltaT from its own Courant number (maxCo on the mass flux,
        maxAlphaCo on the volume flux where the face average of alpha is between the two spread bounds), smoothed so
        that neighbours differ by at most 1 + rDeltaTSmoothingCoeff, and from the third step on let fall by at most
        rDeltaTDampingCoeff a step."""
        if not self.lts:
            return super().time_scale()
        ops, V = self.ops, self.mesh.V
        rho = self.alpha.internal * self.rho1 + (1.0 - self.alpha.internal) * self.rho2      # self.rho's, from the state
        r = np.maximum(1.0 / self.maxDeltaT, ops.sum_mag(self.rhoPhi) / ((2.0 * self.maxCo) * V * rho))
        if self.maxAlphaCo < self.maxCo:
            bar = ops.face_average(ops.interp(self.alpha.internal, self._alpha_b()))
            lo, hi = self.alphaSpread
            r = np.maximum(r, ((bar >= lo) & (bar <= hi)) * ops.sum_mag(self.phi) / ((2.0 * self.maxAlphaCo) * V))
        if self.smoothing and self.smoothing_coeff < 1:
            r, self.smooth_sweeps = smooth(ops, r, self.smoothing_coeff, self.n_smooth)
        if self.damping_coeff < 1:      # damp_w: 0 in a run's first two steps, then 1 (the device program's counter)
            w = float(self.time > 1) if self.damp_w is None else self.damp_w
            r = np.maximum(r, (w * (1.0 - self.damping_coeff)) * self.rDeltaT)
        self.rDeltaT = r
        return r

    def _fit_write(self):
        """Time::adjustDeltaT: a whole number of steps to the next write time, the step at most doubled or cut to a fifth."""
        if self.write_interval is None:
            return
        left = max(0.0, (self.write_index + 1) * self.write_interval - (self.t - self.t_start))
        new = left / max(1, int(np.floor(left / self.deltaT + 0.5)))       # C's round: halves go up
        self.deltaT = min(new, 2.0 * self.deltaT) if new >= self.deltaT else max(new, 0.2 * self.deltaT)

    def set_deltaT(self):
        """setInitialDeltaT.H before the first step, then VoF/setDeltaT.H: the step follows maxCo and maxAlphaCo, growing
        by at most a fifth."""
        if self.time == 0:
            co, _ = self.courant()
            if co > SMALL:
                self.deltaT = min(self.maxCo * self.deltaT / co, min(self.deltaT, self.maxDeltaT))
                self._fit_write()
        co, aco = self.courant()
        f = min(self.maxCo / (co + SMALL), self.maxAlphaCo / (aco + SMALL))
        self.deltaT = min(min(min(f, 1.0 + 0.1 * f), 1.2) * self.deltaT, self.maxDeltaT)
        self._fit_write()

    def run(self, end=None, on_write=None):
        """Steps to endTime; on_write(solver) at every write time of an adjustable run."""
        end = _scalar(self.case.control["endTime"]) if end is None else end
        while self.t < end - 0.5 * self.deltaT:          # Time::run
            self.step()
            if self.write_interval is not None:
                i = int((self.t - self.t_start + 0.5 * self.deltaT) / self.write_interval)
                if i > self.write_index:
                    self.write_index = i
                    if on_write is not None:
                        on_write(self)

    # ---- what goes into PimpleFoam's step -----------------------------------------------------------------------
    def before_momentum(self, rDeltaT):
        """alpha with the old flux, then the mass flux and the mixture properties of the new alpha."""
        self.rho0, _ = self._props()
        aphi = self.alpha_step(rDeltaT)
        self.rhoPhi = aphi * (self.rho1 - self.rho2) + self.phi * self.rho2
        self.rho, self.mu = self._props()

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(rho, U); the turbulence fields carry no density. Euler only, so c is 1."""
        if f is not self.U:
            return super()._ddt(f, rDeltaT, old, c)
        return self.ops.ddt(f, rDeltaT, self.rho0.internal[:, None] * old, self.rho.internal)

    def hold_grad(self):
        """fvSolution's `cache { grad(U); }`: OpenFOAM makes grad(U) anew only when U is assigned, and a matrix's
        constructor updates U's patches without telling the cache. So the momentum matrix reads the gradient the
        turbulence model made last (validate() at a start, correct() after a step), with the patch values of that
        moment: the start value of a patch the tutorial wrote as zero, an outlet scaled by the alpha before this
        step's. Nothing assigns U or its patches between that moment and the start of the next step, so the gradient
        taken there is the cached one, on the host and in a device program alike."""
        if "grad(U)" in self.case.solution.get("cache", {}):
            self.U.grad_held = self.ops.grad(self.U)

    def momentum(self, res, stress=True):
        """div(rhoPhi, U) - laplacian(mu, U) - div(mu dev2(T(grad U))), mu = rho (nu + nut)."""
        ops, U, mu = self.ops, self.U, self.mu
        mub = {k: b.value for k, b in mu.bc.items()}
        mu = mu.internal
        if self.turb is not None:
            nut, rho = self.turb.nut, self.rho
            mu = mu + rho.internal * nut.internal
            mub = {k: v + rho.bc[k].value * nut.bc[k].value for k, v in mub.items()}
        _, scheme = self.case.div_scheme("div(rhoPhi,U)")
        UEqn = ops.div(self.rhoPhi, U, scheme, bounded=False)
        gU, gUb = ops.grad(U)
        UEqn -= ops.laplacian(ops.interp(mu, mub), U)
        T = mu[:, None, None] * _dev2T(gU)
        Tb = {k: mub[k][:, None, None] * _dev2T(v) for k, v in gUb.items()}
        UEqn.source += self.mesh.V[:, None] * ops.surface_integrate(ops.flux_tensor(T, Tb))
        return UEqn

    def _face_force(self):
        """Surface tension interpolate(sigma K) snGrad(alpha) and buoyancy -ghf snGrad(rho), per unit face area."""
        ops = self.ops
        ga, _ = ops.grad(self.alpha)
        gr, _ = ops.grad(self.rho)
        return ops.interp(self.sigma * self.K) * ops.snGrad(self.alpha, ga) - self.ghf * ops.snGrad(self.rho, gr)

    def solve_momentum(self, UEqn, res, name="U"):
        """solve(UEqn == reconstruct((face forces - snGrad(p_rgh)) |Sf|)); UEqn itself is left without them."""
        ops = self.ops
        gp, _ = ops.grad(self.p_rgh)
        f = self.mesh.V[:, None] * ops.reconstruct((self._face_force() - ops.snGrad(self.p_rgh, gp)) * ops.magSf)
        UEqn.source += f
        self._phase("U_solve")
        res["U"] = UEqn.solve(self.case.solver_controls(name))
        self._phase("p_asm")
        UEqn.source -= f

    def correct_pressure(self, UEqn, res, ddt_corr, name):
        """One p_rgh corrector (VoF pEqn.H): the buoyancy and surface-tension fluxes ride with HbyA's, and U comes
        back from the face fluxes by fvc::reconstruct."""
        ops, m, U, p, rho = self.ops, self.mesh, self.U, self.p_rgh, self.rho
        rb = {k: b.value for k, b in rho.bc.items()}
        rAU = 1.0 / UEqn.A()
        rAUf = ops.interp(rAU)
        HbyA = rAU[:, None] * UEqn.H()
        HbyAb = {k: HbyA[b.patch.faceCells] if b.assignable else b.value.copy() for k, b in U.bc.items()}
        phiHbyA = ops.flux(HbyA, HbyAb) + ops.interp(rho.internal * rAU, {k: rb[k] * rAU[m.patch[k].faceCells]
                                                                        for k in rb}) * ddt_corr
        phig = self._face_force() * rAUf * ops.magSf
        phiHbyA = phiHbyA + phig
        for k, b in p.bc.items():        # constrainPressure: fixedFluxPressure takes the gradient that closes the flux
            if type(b) is FixedGradient:     # not zeroGradient, a subclass: that patch keeps its gradient
                q = m.patch[k]
                b.gradient = ((ops.patch_flux(phiHbyA, k) - fvm._dot(q.Sf, U.bc[k].value))
                              / (q.magSf * ops.patch_flux(rAUf, k)))
        pEqn = ops.laplacian(rAUf, p)
        pEqn.source += m.V * ops.surface_integrate(phiHbyA)
        self._phase("p_solve")
        res.setdefault("p_rgh", pEqn.solve(self.case.solver_controls(name), symmetric=True))
        self._phase("flux")
        flux = pEqn.flux()
        self.phi = phiHbyA - flux
        U.internal[:] = HbyA + rAU[:, None] * ops.reconstruct(phig - flux, rAUf)
        U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()

    def write(self, case, time=None):
        for f in self.fields():
            f.write(case, self.time if time is None else time, f.name)

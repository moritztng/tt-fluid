"""Two incompressible phases with a free surface: OpenFOAM's interFoam (volume of fluid, MULES).

A time step moves the phase fraction alpha with the old flux (an implicit upwind predictor, then the higher-order and
interface-compression flux added under the MULES limiter, which keeps alpha between 0 and 1), builds the mixture
density and viscosity from it, and runs PISO on p_rgh = p - rho g.h with the buoyancy and surface-tension fluxes on
the faces. The time step itself is PimpleFoam's: this file supplies what goes into it (the alpha transport before
the momentum equation, the mixture's momentum matrix, the p_rgh corrector).
"""

import numpy as np

from . import fvc, fvm, supported
from . import waves
from .fields import FixedGradient, VolField
from .mesh import NO_BC, Mesh
from .ops import EllOps, FaceOps, Surf
from .pimple import PimpleFoam, field_averages
from .simple import Case, _dev2T, _lookup, _scalar

SMALL, ROOTVSMALL = 1e-15, 1e-150


def _calculated(mesh, name, internal, patches):
    """A cell field with given patch values (OpenFOAM's calculated patches)."""
    f = VolField(name, mesh, np.zeros(mesh.nCells), {p.name: {"type": "calculated"} for p in mesh.patches
                                                     if p.type not in NO_BC})
    f.internal = internal            # assigned, not converted: on the device program these are traced arrays
    for k, b in f.bc.items():
        b.value = patches[k]
    return f


class ContactAngle(FixedGradient):
    """constantAlphaContactAngle: a wall the interface meets at theta0 degrees. InterFoam.mixture turns the interface
    normal on the wall to that angle and sets the gradient from it; `limit` keeps the wall value in [0, 1]."""

    def __init__(self, field, patch, entry):
        self.theta, self.limit = np.deg2rad(_scalar(entry["theta0"])), str(entry["limit"])
        self.clip = False                       # the file's gradient gives the first value as it stands,
        super().__init__(field, patch, entry)
        self.clip = True                        # then OpenFOAM's constructor evaluates the patch, limited
        self.evaluate()

    def evaluate(self):
        unit, dc = (lambda x: np.minimum(np.maximum(x, 0.0), 1.0)), self._dc()
        if self.clip and self.limit == "gradient":      # from the wall value of the last evaluation, as OpenFOAM does
            self.gradient = dc * (unit(self.value + self.gradient / dc) - self.value)
        elif self.clip and self.limit == "zeroGradient":
            self.gradient = self.gradient * 0.0
        super().evaluate()
        if self.clip and self.limit == "alpha":
            self.value = unit(self.value)

    def turn(self, g, deltaN):
        """interfaceProperties::correctContactAngle on the wall's gradient of alpha `g`: returns the vector whose unit
        (v / (|v| + deltaN)) is the normal at the contact angle, and sets the gradient that goes with it."""
        nf, mag = self.patch.nf, np.sqrt(fvm._dot(g, g))
        n = g / (mag + deltaN)[:, None]
        a12, b1 = fvm._dot(n, nf), np.cos(self.theta)
        det = 1.0 - a12 * a12
        b2 = a12 * b1 + np.sqrt(det) * np.sin(self.theta)        # cos(acos(a12) - theta)
        v = nf * ((b1 - a12 * b2) / det)[:, None] + n * ((b2 - a12 * b1) / det)[:, None]
        self.gradient = fvm._dot(v, nf) / (np.sqrt(fvm._dot(v, v)) + deltaN) * mag
        self.evaluate()
        return v


van_leer = fvm.van_leer
# div(phirb,alpha): the limiter of the compression flux's two interpolations (None: linear)
ALPHAR = {"linear": None, "vanLeer": fvm.van_leer, "interfaceCompression": fvm.interface_compression}


def mules_limit(mesh, rDeltaT, psi, phi_b, corr, n_iter, psi_max=1.0, psi_min=0.0, old=None, out=0.0):
    """MULES::limiterCorr with rho 1 and no sources: lambda per face (internal, {patch}) such that adding
    lambda * corr to the bounded flux keeps psi between the extrema of each cell's neighbours, clipped to
    [psi_min, psi_max]. corr: Surf of the flux correction, phi_b: {patch: the full flux}, both outward positive.
    With `old` and `out` it is MULES::limiter, the explicit form: the bounded flux has not been applied yet, so a
    cell's room is counted from its old value less what the bounded flux carries out of it (`out`, per cell)."""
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
    x0 = x if old is None else old
    room_up = mesh.V * (rDeltaT * mx - x0 * rDeltaT) + out        # what a cell may still gain, and lose
    room_down = mesh.V * (x0 * rDeltaT - rDeltaT * mn) - out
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


def mules_limit_ell(ops, rDeltaT, x, xb, fixes, phi_s, corr, n_iter, psi_max=1.0, psi_min=0.0, old=None, out=0.0):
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
    x0 = x if old is None else old
    room_up = ops.V * (rDeltaT * mx - x0 * rDeltaT) + out        # what a cell may still gain, and lose
    room_down = ops.V * (x0 * rDeltaT - rDeltaT * mn) - out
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


class InterFoam(PimpleFoam):
    """interFoam, laminar, static mesh, on the face backend or the cell-centric one (backend="ell")."""

    application, algorithm, ddt, nOuter, turb = "interFoam", "PIMPLE", "Euler", 1, None
    limit, compress = True, True          # the failing arms switch these off

    def __init__(self, case, start="0", log=print, backend="face", dtype=np.float64, ell_order="face", chunk=1 << 16,
                 merge_patches=True, host_solver=None, h_ref=None):
        self.case = c = Case(case)
        supported.check(c.path)
        self.mesh = m = Mesh(case)
        self.ops = ops = EllOps(m, dtype, ell_order, chunk=chunk) if backend == "ell" else FaceOps(m, dtype)
        self.log = log
        t0 = c.path / start
        self.U = VolField.read(m, t0 / "U", registry={"waveVelocity": waves.WaveVelocity})
        self.p = self.p_rgh = VolField.read(m, t0 / "p_rgh", registry={"fixedFluxPressure": FixedGradient})
        ph = [x for x in c.transport["phases"] if x not in ("(", ")")]
        self.alpha = VolField.read(m, t0 / f"alpha.{ph[0]}", registry={"constantAlphaContactAngle": ContactAngle,
                                                                           "waveAlpha": waves.WaveAlpha})
        self.U.name, self.p_rgh.name, self.alpha.name = "U", "p_rgh", f"alpha.{ph[0]}"
        self.rho1, self.rho2 = (_scalar(c.transport[p]["rho"]) for p in ph)
        self.nu1, self.nu2 = (_scalar(c.transport[p]["nu"]) for p in ph)
        self.sigma = _scalar(c.transport["sigma"])
        from .foamio import read_dict, read_field
        g = read_dict(c.path / "constant/g")["value"]
        self.g = np.array([float(x) for x in g if x not in ("(", ")")])
        self.gh, self.ghRef = m.C @ self.g, 0.0
        waves.attach(self, t0)
        self.ghf = ops.face_scalar((m.Cf @ self.g)[:m.nInternalFaces], {p.name: p.Cf @ self.g for p in m.patches
                                                                         if p.type not in NO_BC})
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
        # totalPressure: the flux its entry names (rhoPhi stands from one alpha equation to the next; before the first
        # it is rho_f phi, of phi's sign) and the density's patch value
        self.p_rgh.named_flux = {"rhoPhi": lambda name: self.ops.patch_flux(getattr(self, "rhoPhi", self.phi), name)}
        self.p_rgh.density = lambda name: self.rho2 + (self.rho1 - self.rho2) * fvc.boundary_values(self.alpha)[name]
        for name in ("U", "p_rgh", self.alpha.name, "rho"):       # the non-orthogonal correction of each laplacian and snGrad
            ops.lap_limit[name], ops.sn_limit[name] = supported.correction(c.schemes, name)
        a = _lookup(c.solution["solvers"], self.alpha.name)
        self.nAlphaCorr, self.nLimiterIter = int(_scalar(a["nAlphaCorr"])), int(_scalar(a.get("nLimiterIter"), 3))
        self.cAlpha, self.nAlphaSubCycles = _scalar(a["cAlpha"]), int(_scalar(a["nAlphaSubCycles"]))
        self.MULESCorr = a.get("MULESCorr", ["no"])[0] in ("yes", "true", "on")
        self.alphar = ALPHAR[c.div_scheme("div(phirb,alpha)")[1]]
        alg = c.solution["PIMPLE"]
        self.nCorr, self.nNonOrth, self.nOuter = (int(_scalar(alg.get(k), d)) for k, d in (
            ("nCorrectors", 1), ("nNonOrthogonalCorrectors", 0), ("nOuterCorrectors", 1)))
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
        self.deltaN = 1e-8 / np.cbrt(m.V.mean())
        self.time, self.t = 0, _scalar(c.control.get("startTime"), 0.0)
        self.averages, self.means, self.averaged_time = field_averages(c.control, known=("U",)), {}, 0.0
        self.correct_phi()
        self.mixture()
        if h_ref is not None:
            self.set_reference(h_ref)

    def correct_phi(self):
        """initCorrectPhi.H: at every start, a restart included, interFoam makes the flux it starts from divergence-free
        with a potential (CorrectPhi with coefficient 1: pcorr is zero where p_rgh fixes its value and zeroGradient
        elsewhere, solved with the pcorr entry). A flux written after tight solves is left as it is to round-off; one
        from a loose solve, or the flux of an inlet velocity into a fluid at rest, is not."""
        ops, m = self.ops, self.mesh
        if not any(b.fixes_value for b in self.p_rgh.bc.values()):
            return      # a closed domain: adjustPhi and a reference cell, which no case here needs yet
        pc = VolField("pcorr", m, np.zeros(m.nCells), {k: ({"type": "fixedValue", "value": 0.0} if b.fixes_value else
                                                           {"type": "zeroGradient"}) for k, b in self.p_rgh.bc.items()})
        ops.lap_limit["pcorr"], ops.sn_limit["pcorr"] = ops.lap_limit["p_rgh"], ops.sn_limit["p_rgh"]
        one = ops.interp(np.ones(m.nCells))
        for n in range(self.nNonOrth, -1, -1):
            eqn = ops.laplacian(one, pc)
            eqn.source = eqn.source + m.V * ops.surface_integrate(self.phi)
            eqn.solve(self.case.solver_controls("pcorrFinal" if n == 0 else "pcorr"), symmetric=True)
        self.phi = self.phi - eqn.flux()

    def fields(self):
        return [self.U, self.p_rgh, self.alpha]

    window = 1      # the time steps a device program runs (resident.program.build tells: program_window)

    def program_window(self, n):
        self.window = int(n)

    def _wave_models(self):
        seen = {id(b.model): b.model for f in (self.U, self.alpha) for b in f.bc.values() if getattr(b, "model", None) is not None}
        return list(seen.values())

    def state_levels(self, state):
        """What a device state's p_rgh lacks against OpenFOAM's when the program runs with a reference height."""
        if not self.ghRef:
            return {}
        rho = lambda a: self.rho2 + (self.rho1 - self.rho2) * np.asarray(a, np.float64)
        out = {"p_rgh": -self.ghRef * rho(state[self.alpha.name])}
        out.update({f"p_rgh.{k}": -self.ghRef * rho(state[f"{self.alpha.name}.{k}"]) for k in self.p_rgh.bc})
        return out

    def set_reference(self, h_ref):
        """p_rgh = p - rho (g.h - ghRef), OpenFOAM's hRef: the same pressure in another variable. Without it p_rgh
        is rho_water |g| H through the water and about nothing in the air, and single precision carries the small
        part that moves the air on top of that level (a 0.6 m column: 5886 Pa, 1.8e-4 of the velocity after one
        step of 0.01 s). "auto": the level fitted to the start state; a number: hRef. Set before the first step; a device state is turned back by state_levels."""
        assert self.ghRef == 0.0 and self.time == 0
        rho_b = {k: self.p_rgh.density(k) for k in self.p_rgh.bc}
        rho_c = self.rho2 + (self.rho1 - self.rho2) * np.asarray(self.alpha.internal, np.float64)
        if h_ref == "auto":
            # the level that leaves the least of the start's p_rgh (volume-weighted least squares: the free surface
            # of a hydrostatic state); a start with p_rgh still zero has none, then the highest wet cell
            V, p = self.mesh.V, np.asarray(self.p_rgh.internal, np.float64)
            ref = -float((V * rho_c * p).sum() / (V * rho_c * rho_c).sum())
            if ref == 0.0:
                ref = float(self.gh[rho_c > 0.5 * (self.rho1 + self.rho2)].min())
        else:
            ref = -float(np.linalg.norm(self.g)) * float(h_ref)
        self.ghRef, self.gh, self.ghf = ref, self.gh - ref, self.ghf - ref
        self.p_rgh.internal = self.p_rgh.internal + rho_c * ref
        for k, b in self.p_rgh.bc.items():
            if isinstance(b, FixedGradient):       # the wall's gradient holds the density step across its face
                b.gradient = b.gradient + (rho_b[k] - rho_c[b.patch.faceCells]) * ref * b._dc()
                b.evaluate()
            elif b.fixes_value and not hasattr(b, "p0"):
                raise NotImplementedError(f"reference height: p_rgh patch {k} of type {type(b).__name__}")
        self.p_rgh.patch_level = lambda name: self.p_rgh.density(name) * self.ghRef      # totalPressure's p0 moves along

    def state_holders(self):
        """What a step reads from the last one beside the fields and the flux: a contact-angle wall's gradient, and
        without MULESCorr the interface flux, which the first explicit alpha flux uses before anything rebuilds it."""
        out = []
        for m in self._wave_models():
            # a trace alone would freeze the patch values at the step it was taken at: what a generation model
            # takes from the time is a table the program carries, a row per update of each of its steps
            if self.adjust:
                raise NotImplementedError("wave patches with adjustTimeStep: the table's times are fixed steps")
            for j, row in enumerate(m.table(self.t, self.deltaT, self.nAlphaSubCycles, self.window) or ()):
                for k, v in row.items():
                    out += [(f"wave.{m.patch.name}.{j}.{k}.{w}", (lambda v=v, i=i: v[i]), (lambda x, v=v, i=i: v.__setitem__(i, x)),
                             m.patch.name) for i, w in enumerate(("level", "U", "alpha"))]
        out += [(f"{self.alpha.name}.{k}.gradient", (lambda b=b: b.gradient), (lambda v, b=b: setattr(b, "gradient", v)), k)
               for k, b in self.alpha.bc.items() if isinstance(b, ContactAngle)]
        return out if self.MULESCorr else out + [("nHatf", lambda: self.nHatf, lambda v: setattr(self, "nHatf", v), None)]

    # ---- the mixture -----------------------------------------------------------------------------------------
    def _alpha_b(self):
        return {k: b.value for k, b in self.alpha.bc.items()}

    def mixture(self):
        """The interface of the current alpha: nHatf = Sf . interpolate(grad alpha) / (|.| + deltaN), curvature
        K = -div(nHatf). On a contact-angle wall the normal is turned to the angle first."""
        g, gb = self.ops.grad(self.alpha)
        for k, b in self.alpha.bc.items():
            if isinstance(b, ContactAngle):
                gb[k] = b.turn(gb[k], self.deltaN)
        self.nHatf = self.ops.unit_flux(g, gb, self.deltaN)
        self.K = -self.ops.surface_integrate(self.nHatf)

    def _props(self):
        """(rho, mu) as calculated fields of the current alpha."""
        a, ab = self.alpha.internal, self._alpha_b()
        rho = lambda x, x2=None: x * self.rho1 + (1.0 - (x if x2 is None else x2)) * self.rho2
        lim = lambda x: np.minimum(np.maximum(x, 0.0), 1.0)
        mu = lambda x, r: (lim(x) * self.rho1 * self.nu1 + (1.0 - lim(x)) * self.rho2 * self.nu2) / rho(lim(x)) * r
        # alphaEqn.H takes the second phase's fraction before it corrects the mixture: on a contact-angle wall the
        # density has the first phase's value from after that correction and the second's from before it
        rb = {k: rho(v, self.alpha2b.get(k)) for k, v in ab.items()}
        return (_calculated(self.mesh, "rho", rho(a), rb),
                _calculated(self.mesh, "mu", mu(a, rho(a)), {k: mu(v, rb[k]) for k, v in ab.items()}))

    # ---- alpha -------------------------------------------------------------------------------------------------
    def _limit(self, rDeltaT, un, corr, **explicit):
        """The MULES lambda of a flux correction, in the backend's own form (face loop, or cell-centric slots)."""
        ops, a = self.ops, self.alpha
        if ops.name == "face":
            return mules_limit(self.mesh, rDeltaT, a, un.b, corr, self.nLimiterIter, **explicit)
        return mules_limit_ell(ops, rDeltaT, a.internal, {k: b.value for k, b in a.bc.items()},
                               {k: b.fixes_value for k, b in a.bc.items()}, un, corr, self.nLimiterIter, **explicit)

    def alpha_step(self, rDeltaT, a0):
        """alphaEqn.H over one step of 1 / rDeltaT from the old level a0: returns its alpha flux. With MULESCorr an
        implicit upwind predictor and limited corrections of it, without it MULES::explicitSolve. Runs on either
        backend."""
        ops, a, phi = self.ops, self.alpha, self.phi
        with np.errstate(invalid="ignore", divide="ignore"):      # the padding slots of a row have no area
            phic = ops.interior(self.cAlpha * abs(phi / ops.magSf))
        if self.MULESCorr:      # implicit upwind predictor: ddt(alpha) + div(phi, alpha) = 0
            M = ops.ddt(a, rDeltaT, a0)
            M += ops.div(phi, a, "upwind", bounded=False)
            M.solve(self.case.solver_controls(a.name))
            aphi = ops.scheme_flux(phi, a, None)       # the matrix's flux: phi times the upwind value of the new alpha
            self.mixture()
        for corr in range(self.nAlphaCorr):
            un = ops.scheme_flux(phi, a, van_leer)
            if self.compress and self.alphar is None:      # phir alpha (1 - alpha) on the faces, phir = phic nHatf
                lin = ops.interp(a.internal)
                un = un + ops.interior(phic * self.nHatf * (lin * -1.0 + 1.0) * lin)
            elif self.compress:     # flux(-flux(-phir, 1 - alpha), alpha), both by div(phirb,alpha)'s scheme. A limiter
                # sees the same r and the same cell values for 1 - alpha as for alpha, so alpha's weights serve both
                back = ops.interior(phic * self.nHatf) * -1.0
                un = un + ops.scheme_flux((back - ops.scheme_flux(back, a, self.alphar)) * -1.0, a, self.alphar)
            if self.MULESCorr:
                dphi = un - aphi
                a10, a10b = a.internal.copy(), self._alpha_b()
                dphi = dphi * (self._limit(rDeltaT, un, dphi) if self.limit else 1.0)
                a.internal = (a.internal * rDeltaT - ops.surface_integrate(dphi)) / rDeltaT
                a.correct_bc()
                if corr == 0:
                    aphi = aphi + dphi
                else:               # every corrector after the first is under-relaxed by a half, patch values too
                    a.internal = 0.5 * a.internal + 0.5 * a10
                    for k, b in a.bc.items():
                        b.value = 0.5 * b.value + 0.5 * a10b[k]
                    aphi = aphi + 0.5 * dphi
            else:       # the upwind flux of the current alpha is the bounded one; the rest is limited. Patches: all of it
                aphi = un
                a.correct_bc()      # MULES::explicitSolve opens with it: a contact-angle wall is limited once more
                if self.limit:
                    dphi = ops.interior(un - ops.scheme_flux(phi, a, None))
                    bounded = un - dphi
                    lam = self._limit(rDeltaT, un, dphi, old=a0, out=ops.V * ops.surface_integrate(bounded))
                    aphi = bounded + dphi * lam
                a.internal = (a0 * rDeltaT - ops.surface_integrate(aphi)) / rDeltaT
                a.correct_bc()
            self.alpha2b = {k: b.value for k, b in a.bc.items() if isinstance(b, ContactAngle)}
            self.mixture()
        return aphi

    # ---- the time step -----------------------------------------------------------------------------------------
    def courant(self):
        """(Co, interface Co) of the current flux: 0.5 max(sum over a cell's faces of |phi| / V) deltaT, the second
        over the cells with 0.01 <= alpha <= 0.99 (CourantNo.H, alphaCourantNo.H)."""
        s = self.ops.sum_mag(self.phi) / self.mesh.V
        a = self.alpha.internal
        near = (a >= 0.01) & (a <= 0.99)
        return 0.5 * s.max() * self.deltaT, 0.5 * (near * s).max() * self.deltaT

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
    def step(self):
        self.alpha2b = {}
        self.alpha0, (self.rho0, _) = self.alpha.internal.copy(), self._props()        # the old time level
        res = super().step()
        for m in self._wave_models():      # a device program's table: the next step's rows move up
            m.advance()
        return res

    iterate = step

    def before_momentum(self, rDeltaT):
        """alpha with the current flux, then the mass flux and the mixture properties of the new alpha."""
        n = self.nAlphaSubCycles         # alphaEqnSubCycle.H: n steps of deltaT / n with the one flux, rhoPhi their mean
        # a wave model is recomputed when the time index moves, and a sub-cycle moves it: (time, key of the index)
        self.wave_clock = (self.t + self.deltaT / n, (self.time, 0 if n > 1 else -1))
        aphi = self.alpha_step(rDeltaT * n, self.alpha0)      # every outer corrector starts from the time step's old alpha
        for k in range(1, n):
            self.wave_clock = (self.t + self.deltaT * (k + 1) / n, (self.time, k))
            aphi = aphi + self.alpha_step(rDeltaT * n, self.alpha.internal.copy())
        self.wave_clock = (self.t + self.deltaT, (self.time, -1))
        for b in self.U.bc.values():        # the momentum assembly updates the velocity patches (updateCoeffs)
            if isinstance(b, waves.WaveVelocity):
                b.evaluate()
        self.rhoPhi = aphi * ((self.rho1 - self.rho2) / n) + self.phi * self.rho2
        self.rho, self.mu = self._props()
        if any(isinstance(b, ContactAngle) for b in self.alpha.bc.values()):
            # interFoam.C corrects the mixture once more after the alpha equation. That moves nothing but a
            # contact-angle wall (its gradient and value); the density and the viscosity are of the wall value before
            self.mixture()

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(rho, U). Euler only, so c is 1."""
        return self.ops.ddt(f, rDeltaT, self.rho0.internal[:, None] * old, self.rho.internal)

    def momentum(self, res, stress=True):
        """div(rhoPhi, U) - laplacian(mu, U) - div(mu dev2(T(grad U)))."""
        ops, U, mu = self.ops, self.U, self.mu
        mub = {k: b.value for k, b in mu.bc.items()}
        _, scheme = self.case.div_scheme("div(rhoPhi,U)")
        UEqn = ops.div(self.rhoPhi, U, scheme, bounded=False)
        gU, gUb = ops.grad(U)
        UEqn -= ops.laplacian(ops.interp(mu.internal, mub), U)
        T = mu.internal[:, None, None] * _dev2T(gU)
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
            if isinstance(b, FixedGradient):
                q = m.patch[k]
                b.gradient = ((ops.patch_flux(phiHbyA, k) - fvm._dot(q.Sf, U.bc[k].value))
                              / (q.magSf * ops.patch_flux(rAUf, k)))
        for n in range(self.nNonOrth, -1, -1):       # correctNonOrthogonal(): again with the correction of the p just solved
            pEqn = ops.laplacian(rAUf, p)
            pEqn.source = pEqn.source + m.V * ops.surface_integrate(phiHbyA)   # not in place: without a correction the source is a constant of the trace
            self._phase("p_solve")
            res.setdefault("p_rgh", pEqn.solve(self.case.solver_controls(name if n == 0 else p.name), symmetric=True))
        self._phase("flux")
        flux = pEqn.flux()
        self.phi = phiHbyA - flux
        U.internal[:] = HbyA + rAU[:, None] * ops.reconstruct(phig - flux, rAUf)
        U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()

    def write(self, case, time=None):
        for f in self.fields():
            f.write(case, self.time if time is None else time, f.name)

"""Transient incompressible flow: OpenFOAM's icoFoam, pisoFoam and pimpleFoam on the operators of simple.py.

A time step is the momentum equation with the time derivative, then PISO pressure correctors on that one matrix;
PIMPLE repeats the pair nOuterCorrectors times. The momentum assembly and the pressure corrector are SimpleFoam's.
"""

import re
import time

import numpy as np

from . import supported
from .fields import FixedFluxPressure
from .ops import EllMatrix, update_coeffs
from .simple import SimpleFoam, _scalar, add_source

GREAT, SMALL = 1e15, 1e-15


def field_averages(control, known=("U", "p")):
    """The fields of controlDict's fieldAverage function objects: {name: (mean, prime2Mean)}. Averaging is over time
    from the first step on, without a window, as OpenFOAM's defaults."""
    out = {}
    for fo, d in (control.get("functions") or {}).items():
        if not isinstance(d, dict) or d.get("type", [""])[0] != "fieldAverage":
            continue
        tok = [t for t in d.get("fields", []) if t not in ("(", ")")]
        i = 0
        while i < len(tok):
            name, j = tok[i], tok.index("}", i)
            e = dict(zip(*[iter(t for t in tok[i + 2:j] if t != ";")] * 2))
            on = lambda k: e.get(k, "off") in ("on", "yes", "true")
            if name not in known or e.get("base", "time") != "time" or "window" in e:
                from .supported import Refused
                raise Refused("the case", [("system/controlDict", f"functions {fo} fields {name}", " ".join(tok[i + 2:j]),
                                            f"{' and '.join(known)}, base time, no window")])
            out[name] = (on("mean"), on("prime2Mean"))
            i = j + 1
    return out


def _sqr(x):
    """x x: the square of a scalar field, the symmTensor (xx xy xz yy yz zz) of a vector field."""
    if np.ndim(x) == 1:
        return x * x
    return np.stack([x[:, i] * x[:, j] for i in range(3) for j in range(i, 3)], axis=1)


def _floor_pos(x, single):
    """floor(x) for 0 <= x < 2^23 (fp32) or 2^52 (fp64) via round-to-nearest-even, traceable to the device."""
    big = np.float32(2.0 ** 23) if single else 2.0 ** 52
    r = (x + big) - big
    return np.where(r > x, r - 1.0, r)


def is_orthogonal_mesh(mesh, ops=None):
    """True when every internal face (and any cyclic pair) has zero non-orthogonal correction."""
    dc = mesh.nonOrthDeltaCoeffs
    if dc.size == 0:
        return True
    dc_max = max(abs(float(dc.min())), abs(float(dc.max())))
    if dc_max <= 0.0:
        return False
    tol = 1e-9 * dc_max
    corr = mesh.nonOrthCorrectionVectors
    if corr.size and max(abs(float(corr.min())), abs(float(corr.max()))) > tol:
        return False
    d0 = mesh.deltaCoeffs
    n = dc.size
    step = 65536
    for i in range(0, n, step):
        diff = dc[i:i + step] - d0[i:i + step]
        if max(abs(float(diff.min())), abs(float(diff.max()))) > tol:
            return False
    e = getattr(ops, "e", None)
    if e is not None and getattr(e, "cy", None):
        for k in ("corrO", "corrN"):
            if k in e.cy and e.cy[k].size and max(abs(float(e.cy[k].min())), abs(float(e.cy[k].max()))) > tol:
                return False
        if "dc" in e.cy and "dco" in e.cy and e.cy["dc"].size:
            diff = e.cy["dc"] - e.cy["dco"]
            if max(abs(float(diff.min())), abs(float(diff.max()))) > tol:
                return False
    return True


def apply_orthogonal_fastpath(mesh, ops, names):
    """Promote corrected laplacian/snGrad schemes to orthogonal when mesh non-orthogonality is zero."""
    if not is_orthogonal_mesh(mesh, ops):
        return False
    for name in names:
        ops.lap_limit[name] = "orthogonal"
        ops.sn_limit[name] = "orthogonal"
    return True



class _StepResiduals(dict):
    """A time step's residuals, as mesh.data().solverPerformanceDict() keeps them for pimpleControl: beside the
    report itself, the initial residual of each field's first and latest solve of the step (a vector's largest
    component)."""

    def __init__(self):
        super().__init__()
        self.first, self.last = {}, {}

    def _note(self, name, r):
        m = float(np.max(np.asarray(r, float)))
        self.first.setdefault(name, m)
        self.last[name] = m

    def __setitem__(self, name, r):
        self._note(name, r)
        super().__setitem__(name, r)

    def setdefault(self, name, r):
        self._note(name, r)
        return super().setdefault(name, r)

    def update(self, other):
        for name, r in other.items():
            self[name] = r


class PimpleFoam(SimpleFoam):
    """The solver controlDict's `application` names (icoFoam, pisoFoam or pimpleFoam), one `step()` per time step."""

    outer_control = ()      # PIMPLE's residualControl entries, read by the solvers that take it (rhoPimpleFoam)

    def hold_grad(self):
        """At the start of a step: interFoam takes the grad(U) its momentum matrix reads here when fvSolution caches it."""

    def __init__(self, case, application=None, **kw):
        from .simple import Case
        c = Case(case)
        self.application = application or c.control["application"][0]
        if self.application not in supported.TRANSIENT:
            raise ValueError(f"{case}: application {self.application} is not a transient solver")
        self.algorithm = "PISO" if self.application in ("icoFoam", "pisoFoam") else "PIMPLE"
        if self.application == "icoFoam":     # laminar by definition: no turbulence model, no stress term
            kw["turbulence"] = False
        # turbulentInlet's random numbers: OpenFOAM's own in double precision (the reference), the generator a
        # device can run in single precision (fields.small_random), or wherever small_random=True asks for it
        small = kw.pop("small_random", np.dtype(kw.get("dtype", np.float64)) == np.float32)
        super().__init__(case, **kw)
        if self.mrf is not None or (self.porous is not None and self.application != "rhoPimpleFoam"):
            raise NotImplementedError(f"{self.application} with MRF or porous zones")
        # createFields.H: createPhi takes the patch values of the file, then turbulence->validate() evaluates U's
        # patches (turbulentInlet's first draw, at time index 0) before the first nut
        starts = [b.start for b in self.U.bc.values() if hasattr(b, "start")]
        if starts:
            from .turbulence import LESEddyViscosity
            if self.turb is not None and not isinstance(self.turb, LESEddyViscosity):
                raise NotImplementedError("turbulentInlet with a RAS model")
            for b in self.U.bc.values():
                if hasattr(b, "start"):
                    if small:
                        b.use_small_random()
                    if self.draws_at_start:
                        b.start()
            if self.turb is not None:
                self.turb.validate(self.U.internal.dtype)
        alg = self.case.solution[self.algorithm]
        self.nCorr = int(_scalar(alg.get("nCorrectors"), 1))
        self.nOuter = int(_scalar(alg.get("nOuterCorrectors"), 1)) if self.algorithm == "PIMPLE" else 1
        self._outer_ini = {}
        self.momentumPredictor = alg.get("momentumPredictor", ["yes"])[0] in ("yes", "true", "on")
        # pimpleControl::turbCorr(); pisoFoam corrects the model once per step whatever the key says
        self.turb_every_outer = (self.application == "pimpleFoam"
                                 and alg.get("turbOnFinalIterOnly", ["yes"])[0] in ("no", "false", "off"))
        self.ddt = self.case.schemes["ddtSchemes"]["default"][0]
        if self.ddt not in ("Euler", "backward"):
            raise NotImplementedError(f"ddtSchemes {self.ddt}")
        self.deltaT = _scalar(self.case.control["deltaT"])
        self.deltaT0 = GREAT             # backward's first step is Euler (backwardDdtScheme::deltaT0_)
        self.t = _scalar(self.case.control.get("startTime"), 0.0)
        self.averages = field_averages(self.case.control)
        self.means, self.averaged_time = {}, 0.0   # <field>Mean, <field>Prime2Mean over the cells
        # pimpleFoam, rhoPimpleFoam and buoyantPimpleFoam adjust the time step (setInitialDeltaT.H, setDeltaT.H);
        # icoFoam and pisoFoam ignore the key
        ctl = self.case.control
        self.adjust = (self.application in ("pimpleFoam", "rhoPimpleFoam", "buoyantPimpleFoam")
                       and str(ctl.get("adjustTimeStep", ["no"])[0]) in ("yes", "true", "on"))
        self.maxCo, self.maxDeltaT = _scalar(ctl.get("maxCo"), 1.0), _scalar(ctl.get("maxDeltaT"), GREAT)
        self.write_interval = (_scalar(ctl["writeInterval"])
                               if ctl.get("writeControl", [""])[0] in ("adjustable", "adjustableRunTime") else None)
        self.t_start, self.write_index = _scalar(ctl.get("startTime"), 0.0), 0
        self.old = None                  # [fields, U patch values, phi] of the step before the last one, for backward
        self.w00 = 0.0                   # 0 until that level exists (the first step is Euler), then 1
        self._piso_cache = None
        names = [self.U.name, self.p.name]
        if self.turb is not None:
            names.extend(self.turb.solves)
        apply_orthogonal_fastpath(self.mesh, self.ops, names)

    draws_at_start = True    # turbulentInlet's draw at time index 0 (see __init__)
    turb_every_outer = False      # PIMPLE turbOnFinalIterOnly no: the turbulence model in every outer corrector

    def program_refusals(self):
        """What the host solver takes and the device program has not been read with."""
        return ["turbOnFinalIterOnly no"] if self.turb_every_outer else []

    def _ddt_coeffs(self):
        """(coefft, coefft0, coefft00) of backward at the current pair of time steps; Euler is (1, 1, 0). w00 scales
        the second-order part, so the device program holds one scalar instead of branching on the step number."""
        if self.ddt == "Euler":
            return 1.0, 1.0, 0.0
        dt = self.deltaT
        dt0 = dt if not hasattr(self.deltaT0, "tr") and self.deltaT0 == GREAT else self.deltaT0
        c00 = self.w00 * (dt * dt / (dt0 * (dt + dt0)))
        c = 1.0 + self.w00 * (dt / (dt + dt0))
        return c, c + c00, c00

    def old_old(self):
        """The level before the old one. Before the first step it is a copy of the fields, weighted by w00 = 0."""
        if self.old is None:
            self.old = [{f.name: f.internal.copy() for f in self.transported()}, {k: b.value.copy() for k, b in self.U.bc.items()},
                        self.phi]
        return self.old

    def courant(self):
        """CourantNo.H: 0.5 max(sum over a cell's faces of |phi| / V) deltaT."""
        return self._courant_rates()[0] * self.deltaT

    def _courant_rates(self):
        """(0.5 max(sum(|phi|) / V), None); subclasses add density (rhoPimpleFoam) or interface Co (interFoam)."""
        phi, ops = self.phi, self.ops
        mag = ops.surface(np.abs(phi.i), {k: np.abs(v) for k, v in phi.b.items()}) if hasattr(phi, "b") else np.abs(phi)
        return 0.5 * ops.surface_integrate(mag).max(), None

    first = None    # 1 before the first step of a run and 0 after it; the device program sets its traced form

    def _fit_write(self, dt):
        """Time::adjustDeltaT: a whole number of steps to the next write time, the step at most doubled or cut to a
        fifth. Written as arithmetic (no branch on a value), so the device program traces the same lines."""
        if self.write_interval is None:
            return dt
        single = hasattr(dt, "tr") and np.dtype(dt.tr.dtype) == np.float32
        big = np.float32(2.0 ** 23) if single else 2.0 ** 52
        left = np.maximum(0.0, (self.write_index + 1.0) * self.write_interval - (self.t - self.t_start))
        nsteps = left / np.maximum(dt, SMALL)
        n = np.maximum(1.0, _floor_pos(np.minimum(nsteps, big - 1.0) + 0.5, single))
        new = left / n
        fitted = np.where(new >= dt, np.minimum(new, 2.0 * dt), np.maximum(new, 0.2 * dt))
        return np.where(nsteps < big - 1.0, fitted, dt)

    def set_deltaT(self):
        """setInitialDeltaT.H before the first step, then setDeltaT.H (and VoF/setDeltaT.H when maxAlphaCo applies):
        the time step of the coming step from the Courant number of the current flux. Written as arithmetic (no branch
        on a value), so the device program traces the same lines."""
        first = float(self.time == 0) if self.first is None else self.first
        rate, arate = self._courant_rates()
        dt = self.deltaT
        co = rate * dt                                       # setInitialDeltaT.H: before the first step only
        cut = np.minimum(self.maxCo * dt / np.maximum(co, SMALL), np.minimum(dt, self.maxDeltaT))
        cut = self._fit_write(cut)
        dt = np.where((first > 0.5) & (co > SMALL), cut, dt)
        f = self.maxCo / (rate * dt + SMALL)                 # setDeltaT.H
        if arate is not None:
            f = np.minimum(f, self.maxAlphaCo / (arate * dt + SMALL))
        dt = np.minimum(np.minimum(np.minimum(f, 1.0 + 0.1 * f), 1.2) * dt, self.maxDeltaT)
        dt = self._fit_write(dt)
        self.deltaT = dt if hasattr(dt, "tr") else float(dt)

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(f): c f / deltaT against `old`, the old levels with their coefficients folded in."""
        return self.ops.ddt(f, rDeltaT, old, c)

    def transported(self):
        """The fields a step keeps the old level of."""
        return [self.U, *(self.turb.fields()[:-1] if self.turb is not None else ())]

    def _old_flux(self, U0, U0b, level=0):
        """The flux of the interpolated old velocity, which fvc::ddtCorr takes from the old flux (level 1: of the
        level before the old one)."""
        return self.ops.flux(U0, U0b)

    def _level00(self, x00):
        """A field of the level before the old one as `_ddt` wants it beside the old one."""
        return x00

    def _ddt_coupling(self, phiCorr0, phi0):
        return self.ops.ddt_coupling(phiCorr0, phi0, self.U)

    def after_momentum(self, res):
        """What an outer corrector solves between the momentum equation and the pressure: the compressible energy."""

    def time_scale(self):
        """1 / deltaT of the coming step: one number here, a cell field under interFoam's localEuler."""
        return 1.0 / self.deltaT

    def before_momentum(self, rDeltaT):
        """What an outer corrector transports before its momentum equation: nothing here, interFoam's alpha."""

    def after_turbulence(self):
        pass

    def correct_pressure(self, UEqn, res, ddt_corr=None, name="p"):
        """Incompressible PISO/PIMPLE pressure corrector with PISO-invariant hoisting across nCorrectors."""
        if self.application not in ("icoFoam", "pisoFoam", "pimpleFoam"):
            return super().correct_pressure(UEqn, res, ddt_corr, name)
        ops, m, U, p = self.ops, self.mesh, self.U, self.p
        V = ops.V[:, None]
        cache = getattr(self, "_piso_cache", None)
        if cache is None or cache[0] != id(UEqn):
            rAU = 1.0 / UEqn.A()
            rAUf = self._rAUf(rAU)
            ddt_term = rAUf * ddt_corr if ddt_corr is not None else None
            rAtU = 1.0 / (1.0 / rAU - UEqn.H1()) if self.consistent else rAU
            rAtUf = self._rAUf(rAtU) if self.consistent else rAUf
            dr_f = self._rAUf(rAtU - rAU) if self.consistent else None
            p_skel = None
            if (ops.name == "ell" and self.nNonOrth == 0
                    and ops.lap_limit.get(p.name) == "orthogonal" and self.matrix_hook is None):
                e = ops.e
                gms = rAtUf * e.magSf
                off = np.where(e.internal, e.dco * gms, 0)
                diag = -ops.rowsum(off)
                static_bc = all(type(b).__name__ in ("ZeroGradient", "FixedValue", "Empty",
                                                     "Symmetry", "SymmetryPlane", "Wedge", "Cyclic")
                                for b in p.bc.values())
                if static_bc:
                    update_coeffs(p)
                    ic, bc = ops._bc_coeffs(p, "gradient")
                    bdiag, bsrc = ops._scale_bc(gms, ic, bc)
                    if self.pref is not None:
                        src_ref = diag * self.pref[1]
                        diag_ref = diag * self.pref[0]
                    else:
                        src_ref, diag_ref = None, diag
                    diag_sum = diag_ref + ops.rowsum(bdiag)
                    p_skel = ("static", diag_ref, off, bdiag, bsrc, src_ref, diag_sum)
                else:
                    static_ic = all(type(b).__name__ in ("ZeroGradient", "FixedValue", "TotalPressure", "FixedGradient",
                                                         "FixedFluxPressure", "Empty", "Symmetry",
                                                         "SymmetryPlane", "Wedge", "Cyclic")
                                    for b in p.bc.values())
                    diag_sum = None
                    if static_ic:
                        update_coeffs(p)
                        ic0, bc0 = ops._bc_coeffs(p, "gradient")
                        bdiag0, _ = ops._scale_bc(gms, ic0, bc0)
                        diag_ref = diag * self.pref[0] if self.pref is not None else diag
                        diag_sum = diag_ref + ops.rowsum(bdiag0)
                    p_skel = ("dyn", gms, diag, off, diag_sum)
            cache = (id(UEqn), rAU, rAtU, rAtUf, ddt_term, dr_f, p_skel)
            self._piso_cache = cache
        _, rAU, rAtU, rAtUf, ddt_term, dr_f, p_skel = cache

        HbyA = rAU[:, None] * UEqn.H()
        HbyAb = {k: HbyA[b.patch.faceCells] if b.assignable else b.value.copy() for k, b in U.bc.items()}
        phiHbyA = self._flux(HbyA, HbyAb)
        if ddt_term is not None:
            phiHbyA = phiHbyA + ddt_term
        if self.consistent:
            gp, _ = ops.grad(p)
            phiHbyA = phiHbyA + dr_f * ops.snGrad(p, gp) * ops.magSf
            HbyA = HbyA - (rAU - rAtU)[:, None] * gp
        for n, b in p.bc.items():
            if isinstance(b, FixedFluxPressure):
                b.set_flux_gradient(ops.patch_flux(phiHbyA, n), U, rAtU)
        alpha, p0, pb0 = self._before_relax_p()
        if p_skel is not None:
            divHbyA = V[:, 0] * ops.surface_integrate(phiHbyA)
            pEqn = lap = EllMatrix(ops, p)
            if p_skel[0] == "static":
                _, diag_ref, off, bdiag, bsrc, src_ref, diag_sum = p_skel
                pEqn.diag, pEqn.off, pEqn.bdiag, pEqn.bsrc = diag_ref, off, bdiag, bsrc
                pEqn._diag_sum = diag_sum
                pEqn.source = src_ref + divHbyA if src_ref is not None else divHbyA
            else:
                _, gms, diag, off, diag_sum = p_skel
                update_coeffs(p)
                ic, bc = ops._bc_coeffs(p, "gradient")
                bdiag, bsrc = ops._scale_bc(gms, ic, bc)
                pEqn.off, pEqn.bdiag, pEqn.bsrc = off, bdiag, bsrc
                if self.pref is not None:
                    pEqn.diag = diag * self.pref[0]
                    pEqn.source = diag * self.pref[1] + divHbyA
                else:
                    pEqn.diag = diag
                    pEqn.source = divHbyA
                pEqn._diag_sum = diag_sum
            self._phase("p_solve")
            r = pEqn.solve(self.case.solver_controls(name), symmetric=True, elliptic=True)
            res.setdefault("p", r)
        else:
            divHbyA = None
            for corr in range(self.nNonOrth + 1):
                if corr:
                    self._phase("p_asm")
                pEqn = lap = ops.laplacian(rAtUf, p)
                if divHbyA is None:
                    divHbyA = V[:, 0] * ops.surface_integrate(phiHbyA)
                add_source(pEqn, divHbyA)
                if self.pref is not None:
                    M = getattr(pEqn, "M", pEqn)
                    add_source(pEqn, M.diag * self.pref[1])
                    M.diag = M.diag * self.pref[0]
                if self.matrix_hook is not None:
                    self.matrix_hook("p", pEqn)
                self._phase("p_solve")
                r = pEqn.solve(self.case.solver_controls(name if corr == self.nNonOrth else "p"),
                               symmetric=True, elliptic=True)
                res.setdefault("p", r)
        self._phase("flux")
        self.phi = phiHbyA - lap.flux()
        self._relax_p(p0, pb0, alpha)
        gp, _ = ops.grad(p)
        U.internal[:] = HbyA - rAtU[:, None] * gp
        U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()

    def model_flux(self):
        """The flux the turbulence model is transported by."""
        return self.phi

    def _turb_relax(self, names, final=None):
        """fvMatrix::relax(): the factor of the equation's name, of nameFinal in the final outer corrector. Read in
        the step (a table of the time has no value at construction)."""
        return {n: 0.0 if final is None else self.case.relax(n + final) for n in names}

    def step(self):
        ops, U, turb = self.ops, self.U, self.turb
        res = {}
        if self.adjust:
            self.set_deltaT()
        rDeltaT = self.time_scale()
        self.case.now = self.t + self.deltaT
        c, c0, c00 = self._c = self._ddt_coeffs()
        # the old-time level: every transported field, U's patch values and the flux
        x0 = {f.name: f.internal.copy() for f in self.transported()}
        U0b, phi0 = {k: b.value.copy() for k, b in U.bc.items()}, self.phi
        self.hold_grad()
        U.time_index = self.time + 1     # turbulentInlet draws once per time index
        # fvc::ddtCorr(U, phi): the part of the old flux that the interpolated old velocity does not carry
        phiCorr0 = phi0 - self._old_flux(x0["U"], U0b)
        coupling = self._ddt_coupling(phiCorr0, phi0)
        if self.ddt == "Euler":
            old, phiCorr = x0, phiCorr0
        else:
            old, phiCorr = {n: c0 * x for n, x in x0.items()}, c0 * phiCorr0
            x00, U00b, phi00 = self.old_old()
            old = {n: x - c00 * self._level00(x00[n]) for n, x in old.items()}
            phiCorr = phiCorr - c00 * (phi00 - self._old_flux(x00["U"], U00b, 1))
        if np.ndim(rDeltaT) == 0:
            ddt_corr = (coupling * rDeltaT) * phiCorr
        else:
            ddt_corr = coupling * ops.interp(rDeltaT) * phiCorr
        ddt = lambda f: self._ddt(f, rDeltaT, old[f.name], c)
        self.time_derivative = ddt
        if turb is not None:
            turb.ddt = ddt
        ico = self.application == "icoFoam"
        pimple = self.algorithm == "PIMPLE"
        if self.outer_control:
            res = _StepResiduals()
        converged = False
        for outer in range(self.nOuter):
            if converged:      # pimpleControl::loop: the corrector after the criteria were met was the final one
                break
            final = outer == self.nOuter - 1
            if not final and outer > 0 and self.outer_control and self._outer_converged(outer + 1, res):
                converged = final = True
            self.final = final      # the device program reports the solves of the final corrector only
            Uname = "UFinal" if final and pimple else "U"
            self._phase("mom")
            self.before_momentum(rDeltaT)
            UEqn = self.momentum(res, stress=not ico)
            self.U.grad_held = None   # the pressure corrector assigns U: the cached gradient is made anew after it
            UEqn += ddt(U)
            if not ico:                 # icoFoam has neither relaxation nor fvOptions
                UEqn.relax(self.case.relax(Uname))
                self._constrain(UEqn)
            if self.momentumPredictor:
                self.solve_momentum(UEqn, res, Uname)
                if self.mean_force is not None:
                    UEqn._solved_offx = None
                    self._correct_mean_force()
            self.after_momentum(res)
            self._piso_cache = None
            for corr in range(self.nCorr):
                last = final and corr == self.nCorr - 1
                self.correct_pressure(UEqn, res, ddt_corr, self.p.name + "Final" if last else self.p.name)
                self._correct_mean_force()
            self._piso_cache = None
            if turb is not None and (final or self.turb_every_outer):
                turb.relax = self._turb_relax(turb.solves, "Final" if final and pimple else "")
                self._phase("turb_asm")
                res.update(turb.correct(self.model_flux(), self._solve_turb))
                self.after_turbulence()
        if self.step_hook is not None:      # sums of the step's final state for the history (forces on a patch)
            res.update(self.step_hook())
        self.old, self.w00 = [x0, U0b, phi0], 1.0
        self.deltaT0 = self.deltaT
        self.t = self.t + self.deltaT
        if self.write_interval is not None:
            single = hasattr(self.deltaT, "tr") and np.dtype(self.deltaT.tr.dtype) == np.float32
            wi = _floor_pos(np.maximum(0.0, (self.t - self.t_start + 0.5 * self.deltaT) / self.write_interval), single)
            self.write_index = (np.maximum(self.write_index, wi) if hasattr(self.deltaT, "tr")
                                else max(self.write_index, int(wi)))
        self.time += 1
        if self.averages:
            self.average()
        return res

    def read_outer_control(self, alg):
        """PIMPLE's residualControl: [(pattern, tolerance, relTol)] in the dictionary's order
        (solutionControl::read; every entry a dictionary with both keys)."""
        out = []
        for name, d in alg.get("residualControl", {}).items():
            if not isinstance(d, dict) or "tolerance" not in d or "relTol" not in d:
                raise NotImplementedError(f"PIMPLE residualControl {name}: OpenFOAM asks for a dictionary with "
                                          "tolerance and relTol")
            out.append((re.compile(name.strip('"')), float(_scalar(d["tolerance"], 0.0)), float(_scalar(d["relTol"], 0.0))))
        return out

    def _outer_converged(self, corr, res):
        """pimpleControl::criteriaSatisfied before outer corrector `corr` (from 2, never the last): every field
        solved so far in this time step that a residualControl entry names must have the initial residual of its
        latest solve below the entry's tolerance, or below relTol times the initial residual of its first solve of
        the step as stored before corrector 2 (so the relative test starts at corrector 3)."""
        checked, achieved = False, True
        for name, last in res.last.items():
            entry = next((e for e in self.outer_control if e[0].fullmatch(name)), None)
            if entry is None:
                continue
            checked = True
            ok = last < entry[1]
            if corr == 2:
                self._outer_ini[name] = res.first[name]
            else:
                ok = ok or last / (self._outer_ini.get(name, 0.0) + 1e-300) < entry[2]
            achieved = achieved and ok
        return checked and achieved

    average_weight = None
    step_hook = None

    def average(self):
        """fieldAverage after a step: mean = a mean + b x with b = deltaT / (time averaged so far), a = 1 - b, and
        prime2Mean = a (prime2Mean + mean mean) + b x x - (new mean) (new mean)."""
        b = self.average_weight          # the device program's: 1 / (steps done + 1), its time step being fixed
        if b is None:
            self.averaged_time += self.deltaT
            b = self.deltaT / self.averaged_time
        a = 1.0 - b
        for name, (mean, prime2) in self.averages.items():
            x = getattr(self, name).internal
            m = self.means.get(name + "Mean", 0.0 * x)
            new = a * m + b * x
            if prime2:
                q = self.means.get(name + "Prime2Mean", 0.0 * _sqr(x))
                self.means[name + "Prime2Mean"] = a * (q + _sqr(m)) + b * _sqr(x) - _sqr(new)
            self.means[name + "Mean"] = new

    iterate = step

    def run(self, max_iter=None, write=True, out=None):
        """Steps to endTime (Time::run: while the time is more than half a step short of it), or max_iter steps."""
        end = _scalar(self.case.control["endTime"])
        t0, history = time.perf_counter(), []
        while len(history) < max_iter if max_iter is not None else self.t < end - 0.5 * self.deltaT:
            history.append(self.step())
            self.log(f"Time = {self.t:.6g} " + " ".join(f"{k}={v:.3e}" for k, v in history[-1].items()))
        wall = time.perf_counter() - t0
        if write:
            self.write(out or self.case.path)
        return history, wall


def open_case(case, fields_only=False, **kw):
    """The solver of a case: InterFoam, PimpleFoam, RhoPimpleFoam, BuoyantPimpleFoam, RhoSimpleFoam or
    BuoyantSimpleFoam when controlDict's application is one of theirs, else SimpleFoam. fields_only: only the
    fields a state is written through (SimpleFoam's), for steady incompressible cases; the others build in full."""
    from .simple import Case
    app = Case(case).control.get("application", ["simpleFoam"])[0]
    if app == "interFoam":
        from .inter import InterFoam
        return InterFoam(case, **kw)
    if app in ("rhoPimpleFoam", "buoyantPimpleFoam"):
        from .rho_pimple import BuoyantPimpleFoam, RhoPimpleFoam
        return (BuoyantPimpleFoam if app in supported.BUOYANT else RhoPimpleFoam)(case, **kw)
    if app in supported.COMPRESSIBLE:
        from .rho_simple import BuoyantSimpleFoam, RhoSimpleFoam
        return (BuoyantSimpleFoam if app in supported.BUOYANT else RhoSimpleFoam)(case, **kw)
    if app in ("icoFoam", "pisoFoam", "pimpleFoam"):
        return PimpleFoam(case, **kw)
    return SimpleFoam(case, fields_only=fields_only, **kw)

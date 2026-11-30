"""Transient incompressible flow: OpenFOAM's icoFoam, pisoFoam and pimpleFoam on the operators of simple.py.

A time step is the momentum equation with the time derivative, then PISO pressure correctors on that one matrix;
PIMPLE repeats the pair nOuterCorrectors times. The momentum assembly and the pressure corrector are SimpleFoam's.
"""

import time

import numpy as np

from .simple import SimpleFoam, _scalar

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


class PimpleFoam(SimpleFoam):
    """The solver controlDict's `application` names (icoFoam, pisoFoam or pimpleFoam), one `step()` per time step."""

    def hold_grad(self):
        """After the turbulence model's correct(): interFoam keeps grad(U) here when fvSolution caches it."""

    def __init__(self, case, application=None, **kw):
        from .simple import Case
        c = Case(case)
        self.application = application or c.control["application"][0]
        if self.application not in ("icoFoam", "pisoFoam", "pimpleFoam"):
            raise ValueError(f"{case}: application {self.application} is not a transient incompressible solver")
        self.algorithm = "PIMPLE" if self.application == "pimpleFoam" else "PISO"
        if self.application == "icoFoam":     # laminar by definition: no turbulence model, no stress term
            kw["turbulence"] = False
        # turbulentInlet's random numbers: OpenFOAM's own in double precision (the reference), the generator a
        # device can run in single precision (fields.small_random), or wherever small_random=True asks for it
        small = kw.pop("small_random", np.dtype(kw.get("dtype", np.float64)) == np.float32)
        super().__init__(case, **kw)
        if self.mrf is not None or self.porous is not None:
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
                    b.start()
            if self.turb is not None:
                self.turb.validate(self.U.internal.dtype)
        alg = self.case.solution[self.algorithm]
        self.nCorr = int(_scalar(alg.get("nCorrectors"), 1))
        self.nOuter = int(_scalar(alg.get("nOuterCorrectors"), 1)) if self.algorithm == "PIMPLE" else 1
        self.momentumPredictor = alg.get("momentumPredictor", ["yes"])[0] in ("yes", "true", "on")
        self.ddt = self.case.schemes["ddtSchemes"]["default"][0]
        if self.ddt not in ("Euler", "backward"):
            raise NotImplementedError(f"ddtSchemes {self.ddt}")
        self.deltaT = _scalar(self.case.control["deltaT"])
        self.deltaT0 = GREAT             # backward's first step is Euler (backwardDdtScheme::deltaT0_)
        self.t = _scalar(self.case.control.get("startTime"), 0.0)
        self.averages = field_averages(self.case.control)
        self.means, self.averaged_time = {}, 0.0   # <field>Mean, <field>Prime2Mean over the cells
        # pimpleFoam alone adjusts the time step (setInitialDeltaT.H, setDeltaT.H); icoFoam and pisoFoam ignore the key
        ctl = self.case.control
        self.adjust = (self.application == "pimpleFoam"
                       and str(ctl.get("adjustTimeStep", ["no"])[0]) in ("yes", "true", "on"))
        self.maxCo, self.maxDeltaT = _scalar(ctl.get("maxCo"), 1.0), _scalar(ctl.get("maxDeltaT"), GREAT)
        self.old = None                  # [fields, U patch values, phi] of the step before the last one, for backward
        self.w00 = 0.0                   # 0 until that level exists (the first step is Euler), then 1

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
            fields = [self.U, *(self.turb.fields()[:-1] if self.turb is not None else ())]
            self.old = [{f.name: f.internal.copy() for f in fields}, {k: b.value.copy() for k, b in self.U.bc.items()},
                        self.phi]
        return self.old

    def courant(self):
        """CourantNo.H: 0.5 max(sum over a cell's faces of |phi| / V) deltaT."""
        return self._half_max_rate() * self.deltaT

    def _half_max_rate(self):
        phi, ops = self.phi, self.ops
        mag = ops.surface(np.abs(phi.i), {k: np.abs(v) for k, v in phi.b.items()}) if hasattr(phi, "b") else np.abs(phi)
        return 0.5 * ops.surface_integrate(mag).max()

    first = None    # 1 before the first step of a run and 0 after it; the device program sets its traced form

    def set_deltaT(self):
        """The time step of the coming step from the Courant number of the current flux. Written as arithmetic
        (no branch on a value), so the device program traces the same lines."""
        first = float(self.time == 0) if self.first is None else self.first
        rate, dt = self._half_max_rate(), self.deltaT
        co = rate * dt                                       # setInitialDeltaT.H: before the first step only
        cut = np.where(co > SMALL, np.minimum(self.maxCo * dt / np.maximum(co, SMALL), np.minimum(dt, self.maxDeltaT)), dt)
        dt = first * cut + (1.0 - first) * dt
        f = self.maxCo / (rate * dt + SMALL)                 # setDeltaT.H
        dt = np.minimum(np.minimum(np.minimum(f, 1.0 + 0.1 * f), 1.2) * dt, self.maxDeltaT)
        self.deltaT = dt if hasattr(dt, "tr") else float(dt)

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(f): c f / deltaT against `old`, the old levels with their coefficients folded in."""
        return self.ops.ddt(f, rDeltaT, old, c)

    def time_scale(self):
        """1 / deltaT of the coming step: one number here, a cell field under interFoam's localEuler."""
        return 1.0 / self.deltaT

    def before_momentum(self, rDeltaT):
        """What an outer corrector transports before its momentum equation: nothing here, interFoam's alpha."""

    def model_flux(self):
        """The flux the turbulence model is transported by."""
        return self.phi

    def step(self):
        ops, U, turb = self.ops, self.U, self.turb
        res = {}
        if self.adjust:
            self.set_deltaT()
        rDeltaT = self.time_scale()
        c, c0, c00 = self._ddt_coeffs()
        # the old-time level: every transported field, U's patch values and the flux
        fields = [U, *(turb.fields()[:-1] if turb is not None else ())]
        x0 = {f.name: f.internal.copy() for f in fields}
        U0b, phi0 = {k: b.value.copy() for k, b in U.bc.items()}, self.phi
        U.time_index = self.time + 1     # turbulentInlet draws once per time index
        # fvc::ddtCorr(U, phi): the part of the old flux that the interpolated old velocity does not carry
        phiCorr0 = phi0 - ops.flux(x0["U"], U0b)
        coupling = ops.ddt_coupling(phiCorr0, phi0, U)
        old, phiCorr = {n: c0 * x for n, x in x0.items()}, c0 * phiCorr0
        if self.ddt == "backward":
            x00, U00b, phi00 = self.old_old()
            old = {n: x - c00 * x00[n] for n, x in old.items()}
            phiCorr = phiCorr - c00 * (phi00 - ops.flux(x00["U"], U00b))
        ddt_corr = coupling * (rDeltaT if np.ndim(rDeltaT) == 0 else ops.interp(rDeltaT)) * phiCorr
        ddt = lambda f: self._ddt(f, rDeltaT, old[f.name], c)
        if turb is not None:
            turb.ddt = ddt
        ico = self.application == "icoFoam"
        pimple = self.algorithm == "PIMPLE"
        for outer in range(self.nOuter):
            final = outer == self.nOuter - 1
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
                self._correct_mean_force()
            for corr in range(self.nCorr):
                last = final and corr == self.nCorr - 1
                self.correct_pressure(UEqn, res, ddt_corr, self.p.name + "Final" if last else self.p.name)
                self._correct_mean_force()
            if turb is not None and final:
                self._phase("turb_asm")
                res.update(turb.correct(self.model_flux(), self._solve_turb))
                self.hold_grad()
        if self.step_hook is not None:      # sums of the step's final state for the history (forces on a patch)
            res.update(self.step_hook())
        self.old, self.w00 = [x0, U0b, phi0], 1.0
        self.deltaT0 = self.deltaT
        self.t += self.deltaT
        self.time += 1
        if self.averages:
            self.average()
        return res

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


def open_case(case, **kw):
    """The solver of a case: InterFoam or PimpleFoam when controlDict's application is one of theirs, RhoSimpleFoam and
    BuoyantSimpleFoam for theirs, else SimpleFoam."""
    from .simple import Case
    app = Case(case).control.get("application", ["simpleFoam"])[0]
    if app == "interFoam":
        from .inter import InterFoam
        return InterFoam(case, **kw)
    from . import supported
    if app in supported.COMPRESSIBLE:
        from .rho_simple import BuoyantSimpleFoam, RhoSimpleFoam
        return (BuoyantSimpleFoam if app in supported.BUOYANT else RhoSimpleFoam)(case, **kw)
    return (PimpleFoam if app in ("icoFoam", "pisoFoam", "pimpleFoam") else SimpleFoam)(case, **kw)

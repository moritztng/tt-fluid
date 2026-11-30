"""Transient incompressible flow: OpenFOAM's icoFoam, pisoFoam and pimpleFoam on the operators of simple.py.

A time step is the momentum equation with the time derivative, then PISO pressure correctors on that one matrix;
PIMPLE repeats the pair nOuterCorrectors times. The momentum assembly and the pressure corrector are SimpleFoam's.
"""

import numpy as np

from .simple import SimpleFoam, _scalar

GREAT, SMALL = 1e15, 1e-15


class PimpleFoam(SimpleFoam):
    """The solver controlDict's `application` names (icoFoam, pisoFoam or pimpleFoam), one `step()` per time step."""

    def __init__(self, case, application=None, **kw):
        from .simple import Case
        c = Case(case)
        self.application = application or c.control["application"][0]
        if self.application not in ("icoFoam", "pisoFoam", "pimpleFoam"):
            raise ValueError(f"{case}: application {self.application} is not a transient incompressible solver")
        self.algorithm = "PIMPLE" if self.application == "pimpleFoam" else "PISO"
        if self.application == "icoFoam":     # laminar by definition: no turbulence model, no stress term
            kw["turbulence"] = False
        super().__init__(case, **kw)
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
        dt, dt0 = self.deltaT, self.deltaT if self.deltaT0 == GREAT else self.deltaT0
        c00 = self.w00 * (dt * dt / (dt0 * (dt + dt0)))
        c = 1.0 + self.w00 * (dt / (dt + dt0))
        return c, c + c00, c00

    def old_old(self):
        """The level before the old one. Before the first step it is a copy of the fields, weighted by w00 = 0."""
        if self.old is None:
            fields = [self.U, *(self.turb.transported if self.turb is not None else ())]
            self.old = [{f.name: f.internal.copy() for f in fields}, {k: b.value.copy() for k, b in self.U.bc.items()},
                        self.phi]
        return self.old

    def courant(self):
        """CourantNo.H: 0.5 max(sum over a cell's faces of |phi| / V) deltaT."""
        phi, ops = self.phi, self.ops
        mag = ops.surface(np.abs(phi.i), {k: np.abs(v) for k, v in phi.b.items()}) if hasattr(phi, "b") else np.abs(phi)
        return 0.5 * float(np.max(ops.surface_integrate(mag))) * self.deltaT

    def set_deltaT(self):
        """The time step of the coming step from the Courant number of the current flux."""
        if self.time == 0:                                   # setInitialDeltaT.H
            co = self.courant()
            if co > SMALL:
                self.deltaT = min(self.maxCo * self.deltaT / co, min(self.deltaT, self.maxDeltaT))
        f = self.maxCo / (self.courant() + SMALL)            # setDeltaT.H
        self.deltaT = min(min(min(f, 1.0 + 0.1 * f), 1.2) * self.deltaT, self.maxDeltaT)

    def step(self):
        ops, U, turb = self.ops, self.U, self.turb
        res = {}
        if self.adjust:
            self.set_deltaT()
        rDeltaT = 1.0 / self.deltaT
        c, c0, c00 = self._ddt_coeffs()
        # the old-time level: every transported field, U's patch values and the flux
        fields = [U, *(turb.transported if turb is not None else ())]
        x0 = {f.name: f.internal.copy() for f in fields}
        U0b, phi0 = {k: b.value.copy() for k, b in U.bc.items()}, self.phi
        # fvc::ddtCorr(U, phi): the part of the old flux that the interpolated old velocity does not carry
        phiCorr0 = phi0 - ops.flux(x0["U"], U0b)
        coupling = ops.ddt_coupling(phiCorr0, phi0, U)
        old, phiCorr = {n: c0 * x for n, x in x0.items()}, c0 * phiCorr0
        if self.ddt == "backward":
            x00, U00b, phi00 = self.old_old()
            old = {n: x - c00 * x00[n] for n, x in old.items()}
            phiCorr = phiCorr - c00 * (phi00 - ops.flux(x00["U"], U00b))
        ddt_corr = coupling * rDeltaT * phiCorr
        ddt = lambda f: ops.ddt(f, rDeltaT, old[f.name], c)
        if turb is not None:
            turb.ddt = ddt
        ico = self.application == "icoFoam"
        pimple = self.algorithm == "PIMPLE"
        for outer in range(self.nOuter):
            final = outer == self.nOuter - 1
            Uname = "UFinal" if final and pimple else "U"
            self._phase("mom")
            UEqn = self.momentum(res, stress=not ico)
            UEqn += ddt(U)
            if not ico:
                UEqn.relax(self.case.relax(Uname))
            if self.momentumPredictor:
                self.solve_momentum(UEqn, res, Uname)
            for corr in range(self.nCorr):
                last = final and corr == self.nCorr - 1
                self.correct_pressure(UEqn, res, ddt_corr, "pFinal" if last else "p")
            if turb is not None and final:
                self._phase("turb_asm")
                r = turb.correct(self.phi, self._solve_turb)
                if r is not None:
                    res["omega"], res["k"] = r
        self.old, self.w00 = [x0, U0b, phi0], 1.0
        self.deltaT0 = self.deltaT
        self.t += self.deltaT
        self.time += 1
        return res

    iterate = step


def open_case(case, **kw):
    """The solver of a case: PimpleFoam when controlDict's application is a transient one, else SimpleFoam."""
    from .simple import Case
    app = Case(case).control.get("application", ["simpleFoam"])[0]
    return (PimpleFoam if app in ("icoFoam", "pisoFoam", "pimpleFoam") else SimpleFoam)(case, **kw)

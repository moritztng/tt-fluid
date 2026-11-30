"""Transient compressible flow: OpenFOAM's rhoPimpleFoam and buoyantPimpleFoam, the time step of pimple.py on the
equations of rho_simple.py.

A step solves the continuity equation for the density its momentum and energy equations see, then per outer corrector
the momentum equation, the energy equation with the time derivative of the kinetic energy and of the pressure, and
PISO correctors whose pressure equation carries psi ddt(p). buoyantPimpleFoam is the same step on buoyantSimpleFoam's
pressure corrector: p_rgh, the buoyancy flux and the gravity work.
"""
import numpy as np

from .fields import VolField
from .ops import add_source
from .pimple import PimpleFoam
from .rho_simple import BuoyantSimpleFoam, RhoSimpleFoam, _sqr
from .simple import _scalar


class RhoPimpleFoam(RhoSimpleFoam, PimpleFoam):
    iterate = PimpleFoam.step
    needs_reference = False
    rho_thermo = False     # heRhoThermo: only where the pressure corrector ends in thermo.correctRho (buoyantPimpleFoam)
    counts_steps = True    # the device program carries `steps`, the steps done over all runs
    steps = None

    def __init__(self, case, **kw):
        super().__init__(case, **kw)
        th = self.thermo
        on = lambda d, key: d.get(key, ["no"])[0] in ("yes", "true", "on")
        alg = self.case.solution["PIMPLE"]
        for what, bad in (("ddtSchemes " + self.ddt, self.ddt != "Euler"), ("transonic", self.transonic),
                          ("consistent", self.consistent), ("heRhoThermo", th.stores_rho and not self.rho_thermo),
                          ("adjustTimeStep", on(self.case.control, "adjustTimeStep")), ("SIMPLErho", on(alg, "SIMPLErho")),
                          ("PIMPLE residualControl", "residualControl" in alg or "outerCorrectorResidualControl" in alg)):
            if bad:
                raise NotImplementedError(f"{self.application} with {what}")
        self.dpdt = np.zeros(self.mesh.nCells, self.ops.dtype)      # fvc::ddt(p) of the last pressure corrector
        self._K = 0.5 * _sqr(self.U.internal)      # the kinetic energy it left: the next step's old level
        self._began = None
        self.p.wave = lambda name: (self.rho_b[name], th.psi_b[name], self.deltaT)      # waveTransmissive's patch state
        # EEqn.H in e: the pressure work is fvc::div(phi / interpolate(rho), p) beside div(phi, K), not div(phi, K + p / rho)
        self._work, th.work = th.work, False
        self._Kf.name = "K"
        self._pf = VolField("p", self.mesh, self.p.internal, {".*": {"type": "fixedValue", "value": 0.0}})

    def _scalars(self):
        return super()._scalars()[0], "K"

    def state_holders(self):
        return super().state_holders() + [("dpdt", lambda: self.dpdt, lambda v: setattr(self, "dpdt", v), None),
                                          ("K", lambda: self._K, lambda v: setattr(self, "_K", v), None)]

    def transported(self):
        return super().transported() + [self.thermo.he]

    def _old_flux(self, U0, U0b):      # ddtCorr(rho, U, phi): of interpolate(rho0 U0)
        return self.ops.flux(self.rho[:, None] * U0, {k: self.rho_b[k][:, None] * v for k, v in U0b.items()})

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(rho, f)."""
        M = self.ops.Sp(rDeltaT * self.rho, f)
        w = self.ops.V * rDeltaT * self._rho0
        add_source(M, (w[:, None] if old.ndim == 2 else w) * old)
        return M

    def before_momentum(self, rDeltaT):
        if self._began != self.time:      # the first outer corrector: the old levels, then rhoEqn.H
            self._began, self._rD = self.time, rDeltaT
            self._rho0, self._p0, self._K0 = self.rho, self.thermo.p.internal.copy(), self._K
            self._rho0_b = self.rho_b
            self._Kfirst = None
            for b in self.p.bc.values():      # waveTransmissive reads p.oldTime() on its patch
                if hasattr(b, "old"):
                    b.old = b.value.copy()
            self.rho = self.rho - self.deltaT * self.ops.surface_integrate(self.phi)
            self._walls = True

    def alphat(self):
        """alphat is the field correctNut stored at the end of the last step, with that step's density: rhoEqn.H has
        moved rho since."""
        if self._began is None:
            return super().alphat()
        return self._alphat(self._rho0, self._rho0_b)

    def after_momentum(self, res):
        if self._walls:      # a wall with a heat capacity moves once per time step, when the energy equation first asks
            th, (_, at) = self.thermo, self.alphat()
            for k, b in th.T.bc.items():
                if hasattr(b, "advance"):
                    b.advance(th.Cp * (th.alpha_b[k] + (at[k] if at else 0.0)), self.deltaT)
                    th.he.bc[k].value = th.he_of(b.value)
            self._walls = False
        self.energy(res)

    def _energy_source(self, K):
        """dpdt - fvc::ddt(rho, K). OpenFOAM makes K's old level at its first use, after the first momentum predictor:
        on the first step of a run it is the K of that step's first outer corrector."""
        w = float(self.time > 0) if self.steps is None else np.minimum(self.steps, 1.0)
        if self._Kfirst is None:      # that first use: later outer correctors of the step keep it as the old level
            self._Kfirst = K
        dKdt = self._rD * (self.rho * K - self._rho0 * (w * self._K0 + (1.0 - w) * self._Kfirst))
        more = super()._energy_source(K)      # buoyantPimpleFoam: the gravity work
        if more is not None:
            dKdt = dKdt - more
        if not self._work:
            return self.dpdt - dKdt
        ops, p, pf = self.ops, self.p, self._pf
        phiv = ops.per(self.phi, ops.interp(self.rho, self.rho_b))
        pf.internal = p.internal
        for k, b in pf.bc.items():
            b.value = p.bc[k].value
        bounded, scheme = self.case.div_scheme("div(phiv,p)")
        div = ops.div(phiv, pf, scheme, bounded=bounded).explicit() / ops.V      # p is held less p_offset
        return -dKdt - div - self.p_offset * ops.surface_integrate(phiv)

    def correct_pressure(self, UEqn, res, ddt_corr=None, name=None):
        """pEqn.H: fvc::ddt(rho) + psi correction(fvm::ddt(p)) joins the pressure equation of simple.py."""
        p, th = self.p, self.thermo
        self.rho, self.rho_b = th.rho()
        w = self.ops.V * self._rD
        self._pddt = w * th.psi, w * (self.rho - self._rho0 - th.psi * p.internal)
        super().correct_pressure(UEqn, res, ddt_corr, name)
        self._K = 0.5 * _sqr(self.U.internal)
        self._limit_p()
        self.rho, self.rho_b = th.rho()
        self.dpdt = self._rD * (th.p.internal - self._p0)

    def _p_ddt(self, pEqn):
        M = getattr(pEqn, "M", pEqn)
        M.diag = M.diag - self._pddt[0]
        add_source(pEqn, self._pddt[1])


class BuoyantPimpleFoam(RhoPimpleFoam, BuoyantSimpleFoam):
    """buoyantPimpleFoam: rhoPimpleFoam's time step with buoyantSimpleFoam's pressure corrector. The corrector ends in
    thermo.correctRho, which leaves heRhoThermo's density at psi p of the new pressure, as hePsiThermo's is."""
    needs_reference = True
    rho_thermo = True
    on_device = False      # the lumped-mass wall and the density update are not in the device program yet

    def __init__(self, case, **kw):
        super().__init__(case, **kw)
        if self._work or self.pMin is not None or self.pMax is not None:
            raise NotImplementedError("buoyantPimpleFoam with the energy in e or pressure limits")
        if self.pref is not None:      # createFields.H: p takes pRefValue in pRefCell; the mass was read before that
            pt = self.thermo.p
            d = _scalar(self.case.solution["PIMPLE"].get("pRefValue"), 0.0) - self.p_offset - float(np.sum(self._hot * pt.internal))
            pt.internal = pt.internal + d
            for b in pt.bc.values():
                b.value = b.value + d

    def _level_p_rgh(self):
        """thermo.correctRho, rho = thermo.rho(), then p_rgh = p - rho gh with its patches evaluated. Where single
        precision keeps the level out of p_rgh, p_rgh takes the change of rho gh alone."""
        rho, rho_b = self.thermo.rho()
        p = self.p
        if self.level:
            p.internal = p.internal - (rho - self.rho) * self.gh
        self.rho, self.rho_b = rho, rho_b
        if not self.level:
            self._set_p_rgh()
        p.correct_bc()

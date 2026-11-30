"""Transient compressible flow: OpenFOAM's rhoPimpleFoam and buoyantPimpleFoam, the time step of pimple.py on the
equations of rho_simple.py.

A step solves the continuity equation for the density its momentum and energy equations see, then per outer corrector
the momentum equation, the energy equation with the time derivative of the kinetic energy and of the pressure, and
PISO correctors whose pressure equation carries psi ddt(p). buoyantPimpleFoam is the same step on buoyantSimpleFoam's
pressure corrector: p_rgh, the buoyancy flux and the gravity work.
"""
import numpy as np

from .fields import FixedFluxPressure, VolField
from .ops import add_source
from .pimple import PimpleFoam
from .rho_simple import BuoyantSimpleFoam, RhoSimpleFoam, _sqr
from .simple import _scalar


class RhoPimpleFoam(RhoSimpleFoam, PimpleFoam):
    iterate = PimpleFoam.step
    needs_reference = False
    rho_thermo = False     # heRhoThermo: only where the pressure corrector ends in thermo.correctRho (buoyantPimpleFoam)
    ddt_schemes = ("Euler", "backward")
    counts_steps = True    # the device program carries `steps`, the steps done over all runs
    steps = None
    _K_old = False
    # rhoPimpleFoam's start evaluates no patch of U: turbulentInlet draws first in the first step (measured on a
    # restart of LES/pitzDaily, where the first step's inlet values are one draw from the file's)
    draws_at_start = False

    def __init__(self, case, **kw):
        super().__init__(case, **kw)
        th = self.thermo
        on = lambda d, key: d.get(key, ["no"])[0] in ("yes", "true", "on")
        alg = self.case.solution["PIMPLE"]
        for what, bad in (("ddtSchemes " + self.ddt, self.ddt not in self.ddt_schemes), ("transonic", self.transonic),
                          ("heRhoThermo", th.stores_rho and not self.rho_thermo),
                          ("PIMPLE outerCorrectorResidualControl", "outerCorrectorResidualControl" in alg),
                          # buoyantPimpleFoam's p_rgh corrector is graded without these two
                          ("SIMPLErho", self.rho_thermo and on(alg, "SIMPLErho")),
                          ("PIMPLE residualControl", self.rho_thermo and "residualControl" in alg)):
            if bad:
                raise NotImplementedError(f"{self.application} with {what}")
        self.outer_control = self.read_outer_control(alg)
        self.turb_every_outer = "turbOnFinalIterOnly" in alg and not on(alg, "turbOnFinalIterOnly")
        self.simple_rho = on(alg, "SIMPLErho")      # rho is what the corrector left: no rhoEqn.H, no psi p before it
        self.dpdt = np.zeros(self.mesh.nCells, self.ops.dtype)      # fvc::ddt(p) of the last pressure corrector
        self._K = 0.5 * _sqr(self.U.internal)      # the kinetic energy it left: the next step's old level
        self._began = None
        # the old levels a step shifts into the levels before them; backward weighs those by 0 in a run's first step
        self._rho0, self._rho0_b, self._p0, self._K0 = self.rho, dict(self.rho_b), th.p.internal.copy(), self._K
        if self.ddt == "backward" and any((self.case.path / "0").glob("*_0")):
            self._read_old_old()
        self.p.wave = lambda name: (self.rho_b[name], th.psi_b[name], self.deltaT)      # waveTransmissive's patch state
        # EEqn.H in e: the pressure work is fvc::div(phi / interpolate(rho), p) beside div(phi, K), not div(phi, K + p / rho)
        self._work, th.work = th.work, False
        self._Kf.name = "K"
        self._pf = VolField("p", self.mesh, self.p.internal, {".*": {"type": "fixedValue", "value": 0.0}})

    def _read_old_old(self):
        """A start from a state that carries old-time files: OpenFOAM's backward takes the level before the old one in
        the first step for every field that has a file (U, rho, p, the flux, the turbulence fields). The energy has
        none: the thermo model gives it the old levels p has, each a copy of the start value. K's are made from U's
        (createK.H), and and with them its old level is the start's."""
        from .fields import VolField as VF
        from .foamio import read_field
        m, path, dtype = self.mesh, self.case.path / "0", self.ops.dtype
        names = ["U", "rho", "p", "phi"] + [f.name for f in self.transported() if f is not self.U and f is not self.thermo.he]
        missing = [n + "_0" for n in names if not (path / (n + "_0")).exists()]
        if missing:
            raise NotImplementedError(f"rhoPimpleFoam with ddtSchemes backward started from old-time files, but without {', '.join(missing)}")
        t = path / "uniform/time"      # without it OpenFOAM's time index starts at 0 and it does not take them as here
        if not t.exists():
            raise NotImplementedError("rhoPimpleFoam with ddtSchemes backward started from old-time files without uniform/time")
        from .foamio import read_dict
        self.deltaT0 = float(read_dict(t)["deltaT0"][0])

        def merged(d, cast=float):      # patch values of a file on the mesh's (merged) patches, one per face
            pv = {k: e["value"] for k, e in d["boundary"].items() if "value" in e}
            for new, parts in m.merged.items():
                pv[new] = np.concatenate([np.broadcast_to(np.asarray(pv.pop(n), cast), (k,)) for n, k in parts])
            return {k: np.broadcast_to(np.asarray(v, cast), (m.patch[k].size,)).copy() for k, v in pv.items() if k in m.patch}
        x00, U00b = {}, {}
        for f in self.transported():
            if f is self.thermo.he:
                x00[f.name] = f.internal.copy()
                continue
            g = VF.read(m, path / (f.name + "_0"))
            x00[f.name] = g.internal.astype(dtype)
            if f is self.U:
                U00b = {k: np.asarray(b.value, dtype) for k, b in g.bc.items()}
        d = read_field(path / "phi_0")
        pv = merged(d)
        self.old, self.w00 = [x00, U00b, self.ops.surface(d["internal"], pv)], 1.0
        d = read_field(path / "rho_0")
        self._rho0 = np.broadcast_to(np.asarray(d["internal"], dtype), self.rho.shape).copy()
        self._rho0_b = {**self._rho0_b, **{k: v.astype(dtype) for k, v in merged(d).items() if k in self._rho0_b}}
        g = VF.read(m, path / "p_0")
        self._p0 = (g.internal - self.p_offset).astype(dtype)
        for k, b in self.p.bc.items():      # waveTransmissive's patch value before the old one
            if hasattr(b, "old"):
                b.old = np.asarray(g.bc[k].value - self.p_offset, dtype)
        # createK.H gives K the old levels U has; with one, K's old level is the start's in the first step too
        self._K0, self._K_old = 0.5 * _sqr(x00["U"]), True

    def _scalars(self):
        return super()._scalars()[0], "K"

    def state_holders(self):
        if self._K_old:      # the program weighs the levels before the old ones by 0 in a run's first step
            raise NotImplementedError("rhoPimpleFoam with ddtSchemes backward started from old-time files on the device")
        if self.ddt == "backward":
            # what a step leaves in its old levels is the next step's level before the old one
            wave = [(k, b) for k, b in self.p.bc.items() if hasattr(b, "old")]
            return super().state_holders() + [
                ("dpdt", lambda: self.dpdt, lambda v: setattr(self, "dpdt", v), None),
                ("K", lambda: self._K, lambda v: setattr(self, "_K", v), None),
                ("rho_00", lambda: self._rho0, lambda v: setattr(self, "_rho0", v), None),
                ("p_00", lambda: self._p0, lambda v: setattr(self, "_p0", v), None),
                ("K_00", lambda: self._K0, lambda v: setattr(self, "_K0", v), None),
                *[(f"rho_00.{k}", (lambda k=k: self._rho0_b[k]), (lambda v, k=k: self._rho0_b.__setitem__(k, v)), k)
                  for k in self._rho0_b],
                *[(f"p_00.{k}", (lambda b=b: b.old), (lambda v, b=b: setattr(b, "old", v)), k) for k, b in wave],
                *self._wall_holders()]
        return super().state_holders() + [("dpdt", lambda: self.dpdt, lambda v: setattr(self, "dpdt", v), None),
                                          ("K", lambda: self._K, lambda v: setattr(self, "_K", v), None),
                                          *self._wall_holders()]

    def _wall_holders(self):
        """The rise of every wall with a heat capacity: its temperature is the start plus this."""
        return [(f"T.{k}.rise", (lambda b=b: b.rise), (lambda v, b=b: setattr(b, "rise", v)), k)
                for k, b in self.thermo.T.bc.items() if hasattr(b, "advance")]

    def transported(self):
        return super().transported() + [self.thermo.he]

    def _old_flux(self, U0, U0b, level=0):      # ddtCorr(rho, U, phi): of interpolate(rho0 U0)
        # both are asked for before `before_momentum` shifts the levels: self.rho is the old density, _rho0 the one before
        rho, rho_b = (self._rho0, self._rho0_b) if level else (self.rho, self.rho_b)
        return self.ops.flux(rho[:, None] * U0, {k: rho_b[k][:, None] * v for k, v in U0b.items()})

    def _level00(self, x00):
        """`_ddt` multiplies the old levels by rho0: rho00 x00 is (rho00 / rho0) x00 there."""
        r = self._rho0 / self.rho
        return (r[:, None] if x00.ndim == 2 else r) * x00

    def _courant_rates(self):
        """compressibleCourantNo.H: 0.5 max((surfaceSum(|phi|) / rho) / V)."""
        phi, ops = self.phi, self.ops
        mag = ops.surface(np.abs(phi.i), {k: np.abs(v) for k, v in phi.b.items()}) if hasattr(phi, "b") else np.abs(phi)
        return 0.5 * (ops.surface_integrate(mag) / self.rho).max(), None

    def _ddt(self, f, rDeltaT, old, c):
        """fvm::ddt(rho, f)."""
        M = self.ops.Sp(rDeltaT * c * self.rho, f)
        w = self.ops.V * (rDeltaT * self._rho0)
        add_source(M, (w[:, None] if old.ndim == 2 else w) * old)
        return M

    def program_refusals(self):
        """What the host solver takes and the device program has not been read with: the list it refuses to trace."""
        d = self.case.solution.get("relaxationFactors", {}).get("fields", {})
        return [what for what, on_ in (("SIMPLErho yes", self.simple_rho),
                                       ("turbOnFinalIterOnly no", self.turb_every_outer),
                                       ("a porosity model", getattr(self, "porous", None) is not None),
                                       ("field relaxation of p", any(k.strip('"').startswith("p") for k in d))) if on_]

    def _relaxed_p(self):      # GeometricField::relax: the Final entry in the final outer corrector
        return self.p.name + ("Final" if self.final else "")

    def before_momentum(self, rDeltaT):
        if self._began != self.time:      # the first outer corrector: the old levels, then rhoEqn.H
            c, c0, c00 = self._c
            self._rho00, self._p00, self._K00 = self._rho0, self._p0, self._K0
            self._began, self._rD = self.time, rDeltaT
            self._rho0, self._p0, self._K0 = self.rho, self.thermo.p.internal.copy(), self._K
            self._rho0_b = dict(self.rho_b)
            self._Kfirst = None
            for b in self.p.bc.values():      # waveTransmissive reads p.oldTime() on its patch
                if hasattr(b, "old"):
                    b.old00 = b.old
                    b.old, b.backward = b.value.copy(), self.ddt == "backward"
            self._walls = True
            if self.simple_rho:
                return
            # rhoEqn.H: fvm::ddt(rho) + fvc::div(phi) = 0
            self.rho = (c0 * self.rho - c00 * self._rho00 - self.deltaT * self.ops.surface_integrate(self.phi)) / c

    def alphat(self):
        """alphat is the field correctNut stored when the turbulence model was last corrected, with the density of
        then (the end of the last step, or with turbOnFinalIterOnly no the last outer corrector): rhoEqn.H and the
        pressure corrector have moved rho since."""
        if self._began is None:
            return super().alphat()
        return self._alphat(*(self._rho_t or (self._rho0, self._rho0_b)))

    _rho_t = None

    def after_turbulence(self):
        if self.turb_every_outer:
            self._rho_t = self.rho, dict(self.rho_b)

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
        w = float(self.time > 0 or self._K_old) if self.steps is None else np.minimum(self.steps, 1.0)
        if self._Kfirst is None:      # that first use: later outer correctors of the step keep it as the old level
            self._Kfirst = K
        c, c0, c00 = self._c
        # backward's level before the old one is then what the old level was a step ago, that first K included
        self._K0 = w * self._K0 + (1.0 - w) * self._Kfirst
        dKdt = self._rD * (c * self.rho * K - c0 * self._rho0 * self._K0 + c00 * self._rho00 * self._K00)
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
        if not self.simple_rho:
            self.rho, self.rho_b = th.rho()
        c, c0, c00 = self._c
        w = self.ops.V
        self._pddt = (w * (self._rD * c * th.psi),
                      w * (self._rD * (c * self.rho - c0 * self._rho0 + c00 * self._rho00 - c * th.psi * p.internal)))
        super().correct_pressure(UEqn, res, ddt_corr, name)
        self._K = 0.5 * _sqr(self.U.internal)
        self._limit_p()
        self.rho, self.rho_b = th.rho()
        self.dpdt = self._rD * (c * th.p.internal - c0 * self._p0 + c00 * self._p00)

    def _p_ddt(self, pEqn):
        M = getattr(pEqn, "M", pEqn)
        M.diag = M.diag - self._pddt[0]
        add_source(pEqn, self._pddt[1])


class BuoyantPimpleFoam(RhoPimpleFoam, BuoyantSimpleFoam):
    """buoyantPimpleFoam: rhoPimpleFoam's time step with buoyantSimpleFoam's pressure corrector. The corrector ends in
    thermo.correctRho, which leaves heRhoThermo's density at psi p of the new pressure, as hePsiThermo's is."""
    needs_reference = True
    rho_thermo = True
    ddt_schemes = ("Euler",)      # backward is not graded with p_rgh and the lumped-mass wall

    def __init__(self, case, **kw):
        super().__init__(case, **kw)
        if self._work or self.consistent or self.pMin is not None or self.pMax is not None:
            raise NotImplementedError("buoyantPimpleFoam with the energy in e, consistent or pressure limits")
        if self.pref is not None:      # createFields.H: p takes pRefValue in pRefCell; the mass was read before that
            pt = self.thermo.p
            d = _scalar(self.case.solution["PIMPLE"].get("pRefValue"), 0.0) - self.p_offset - float(np.sum(self._hot * pt.internal))
            pt.internal = pt.internal + d
            for b in pt.bc.values():
                b.value = b.value + d

    def state_holders(self):
        """The gradient a pressure corrector leaves on p_rgh's fixedFluxPressure patches crosses the step: the next
        momentum predictor takes snGrad(p_rgh) there before a corrector sets it again."""
        return super().state_holders() + [
            (f"{self.p.name}.{k}.gradient", (lambda b=b: b.gradient), (lambda v, b=b: setattr(b, "gradient", v)), k)
            for k, b in self.p.bc.items() if isinstance(b, FixedFluxPressure)]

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

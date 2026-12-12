"""Steady compressible SIMPLE (OpenFOAM's rhoSimpleFoam) on the operators and the pressure corrector of simple.py.

An iteration is the momentum equation with the mass flux, the energy equation in e or h, thermo.correct, the pressure
equation with rho rAU as its diffusivity, and the density from psi p.
"""
from pathlib import Path

import numpy as np

from . import fvc, fvm, supported
from .fields import REGISTRY, FixedFluxPressure, VolField
from .foamio import exists, read_dict, read_field
from .ops import add_source
from .simple import SimpleFoam, _div_with_grad, _scalar
from .thermo import Thermo


def _sqr(v, dims=None):
    if dims is not None and len(dims) < 3 and hasattr(v, "space"):
        return sum(v[..., i] ** 2 for i in dims)
    return v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2


class RhoSimpleFoam(SimpleFoam):
    restart_rho = True      # createFields.H: 0/rho is READ_IF_PRESENT, the relaxed density of a restart

    def __init__(self, case, **kw):
        if kw.get("backend", "face") != "ell":      # the case families here limit a gradient, which FaceOps cannot
            raise NotImplementedError("rhoSimpleFoam runs on backend='ell'")
        # p_offset: the pressure field holds p - p_offset (a gauge pressure), which keeps single precision's digits
        # for the variation instead of the level. The thermo and the pressure work add it back.
        # Single precision holds it less the case's level by default (device_level); double precision absolute.
        single = np.dtype(kw.get("dtype", np.float64)) != np.float64
        self.p_offset = float(kw.pop("p_offset", self.device_level(case) if single else 0.0))
        super().__init__(case, **kw)
        self.thermo.he.flux = self.thermo.T.flux
        if self.turb is not None:      # EddyDiffusivity: Prt of the RAS dictionary, the wall function's own
            from .turbulence import _ras_dict
            self.Prt = _scalar(_ras_dict(self.case.path).get("Prt", 1.0))
            a = VolField.read(self.mesh, self.case.path / "0/alphat",
                              registry={"compressible::alphatWallFunction": REGISTRY["calculated"]})
            for k, b in a.bc.items():
                if b.entry["type"] not in ("calculated", "compressible::alphatWallFunction", "zeroGradient"):
                    raise NotImplementedError(f"alphat patch {k}: {b.entry['type']}")
            self.Prt_b = {k: _scalar(b.entry.get("Prt", 0.85)) if b.entry["type"] != "calculated" else self.Prt
                          for k, b in a.bc.items()}
            self._alphat_zg = [k for k, b in a.bc.items() if b.entry["type"] == "zeroGradient"]
        # the explicit convection of K (or K + p / rho) goes through a field with fixedValue patches
        self._Kf = VolField("Ekp" if self.thermo.energy == "e" else "K", self.mesh, np.zeros(self.mesh.nCells, self.ops.dtype),
                            {".*": {"type": "fixedValue", "value": 0.0}})
        alg = self.case.solution[self.algorithm]
        self.transonic = alg.get("transonic", ["no"])[0] in ("yes", "true", "on")
        # pressureControl: pMin and pMax, or factors of the smallest and largest value on the patches that fix p
        pb = [b.value + self.p_offset for b in self.p.bc.values() if b.fixes_value and b.value.size]
        lim = lambda key, ref: (_scalar(alg[key]) if key in alg else
                                _scalar(alg[key + "Factor"]) * ref(v_.min() if key == "pMin" else v_.max() for v_ in pb)
                                if key + "Factor" in alg else None)
        self.pMin, self.pMax = (None if v is None else v - self.p_offset for v in (lim("pMin", min), lim("pMax", max)))
        # fvOptions limitTemperature: he is held between he(min) and he(max) after its solve
        self.he_limits = [(self.thermo.he_of(_scalar(d["min"])), self.thermo.he_of(_scalar(d["max"])))
                          for _, _, typ, d in supported.fv_options(self.case.path) if typ == "limitTemperature"]

    def _scalars(self):
        tt = read_dict(self.case.path / "constant/thermophysicalProperties").get("thermoType", {})
        return ("e", "Ekp") if tt.get("energy", [""])[0] == "sensibleInternalEnergy" else ("h", "K")

    def _properties(self, dtype):
        self.nu = None      # the viscosity is the thermo's field, mu / rho
        self.thermo = th = Thermo(self.case.path, self.mesh, self._thermo_p())
        if self.p_offset:
            th.p_offset = self.p_offset
            self.p.internal = self.p.internal - self.p_offset
            for k, b in self.p.bc.items():      # only conditions whose level is their value or reference value
                if b.entry["type"] not in ("fixedValue", "zeroGradient", "freestreamPressure", "inletOutlet", "calculated",
                                           "fixedFluxPressure", "waveTransmissive"):
                    raise NotImplementedError(f"p_offset with a {b.entry['type']} patch ({k})")
                b.value = b.value - self.p_offset
                if hasattr(b, "ref"):
                    b.ref = b.ref - self.p_offset
                if hasattr(b, "inf"):      # waveTransmissive: the far field and the old patch value
                    b.inf, b.old = b.inf - self.p_offset, b.old - self.p_offset
                    b.old00 = b.old
        for f in (self.p, th.p, th.T):
            f.internal = f.internal.astype(dtype)
        th.init()
        self.rho, self.rho_b = self._rho_th = th.rho()
        f = self.case.path / "0/rho"      # createFields.H: READ_IF_PRESENT, the relaxed density of a restart
        if exists(f) and self.restart_rho:
            d = read_field(f)
            self.rho = np.broadcast_to(np.asarray(d["internal"], dtype), self.rho.shape).copy()
            for k, parts in {**{k: [(k, 0)] for k in self.rho_b}, **self.mesh.merged}.items():
                if k in self.rho_b:
                    self.rho_b[k] = np.concatenate([np.broadcast_to(np.asarray(
                        d["boundary"][n]["value"], dtype), (self.mesh.patch[k].size if len(parts) == 1 else s,))
                        for n, s in parts])

        for k, b in self.U.bc.items():      # flowRateInletVelocity massFlowRate reads the density's patch value;
            if getattr(b, "mass", False):   # without a value in the file its constructor evaluates it
                b.rho = lambda k=k: self.rho_b[k]
                b.times = lambda a, s, k=k: self.ops.patch_times(k, a, s)
                if "value" not in b.entry:
                    b.update_coeffs()

    def _thermo_p(self):
        """The thermodynamic pressure field: the solved one here."""
        return self.p

    @staticmethod
    def device_level(case):
        """The pressure level a float32 solver of this case holds its pressures less: the mean of 0/p."""
        return float(np.mean(np.asarray(read_field(Path(case) / "0/p")["internal"], np.float64)))

    def state_levels(self, state=None):
        """What a device state's pressures lack against this solver's (resident.program.apply_state)."""
        return {"p": self.device_level(self.case.path) - self.p_offset}

    def _thermo_rho(self):
        """thermo.rho() where the pressure corrector asks for it: psi p of the new pressure (hePsiThermo), or the
        density heRhoThermo stored at its last correct(), before the pressure changed."""
        return self._rho_th if self.thermo.stores_rho else self.thermo.rho()

    time_derivative = None      # a transient solver's fvm::ddt of a field

    def _energy_source(self, K):
        """The energy equation's explicit sources per unit volume, or None. K: the cells' kinetic energy."""

    def fields(self):
        return super().fields() + [self.thermo.he, self.thermo.T]

    def state_holders(self):
        """(name, get, set, patch or None): the density, which is relaxed and so carried between iterations."""
        h = [("rho", lambda: self.rho, lambda v: setattr(self, "rho", v), None)]
        return h + [(f"rho.{k}", (lambda k=k: self.rho_b[k]), (lambda v, k=k: self.rho_b.__setitem__(k, v)), k)
                    for k in self.rho_b]

    def _turb_kw(self):
        return {"fluid": self}

    mu = property(lambda self: self.thermo.mu)
    mu_b = property(lambda self: self.thermo.mu_b)

    def alphat(self):
        """alphat = rho nut / Prt as the model's correctNut left it (cells, patches); compressible::alphatWallFunction
        is the same expression with the patch's Prt. Read at the energy equation, where rho and nut still are what
        they were then."""
        return self._alphat(self.rho, self.rho_b)

    def _alphat(self, rho, rho_b):
        """rho nut / Prt in the cells and on the patches; a zeroGradient patch of 0/alphat takes its cells' value."""
        if self.turb is None:
            return None, None
        nut = self.turb.nut
        a = rho * nut.internal / self.Prt
        ab = {k: rho_b[k] * b.value / self.Prt_b[k] for k, b in nut.bc.items()}
        for k in self._alphat_zg:
            ab[k] = a[self.mesh.patch[k].faceCells]
        return a, ab

    def _create_phi(self):      # compressibleCreatePhi.H: interpolate(rho U) & Sf
        return self.ops.flux(self.rho[:, None] * self.U.internal,
                             {k: self.rho_b[k][:, None] * v for k, v in fvc.boundary_values(self.U).items()})

    def _nuEff(self):
        """rho nuEff = mu + rho * nut, as the momentum equation's diffusivity: (face, cell, patch) values."""
        th = self.thermo
        if self.turb is not None:
            nut = self.turb.nut
            if not th.sutherland:
                mu0 = th.mu0
                cells = mu0 + self.rho * nut.internal
                patches = {k: mu0 + self.rho_b[k] * nut.bc[k].value for k in self.rho_b}
            else:
                cells = th.mu + self.rho * nut.internal
                patches = {k: th.mu_b[k] + self.rho_b[k] * nut.bc[k].value for k in self.rho_b}
        else:
            cells, patches = th.mu, th.mu_b
        return self.ops.interp(cells, patches), cells, patches

    def _flux(self, v, vb):
        rhof = self.ops.interp(self.rho, self.rho_b)
        vf = self.ops.flux(v, vb)
        out = rhof * vf
        if self.transonic:
            self._last_flux = (out, rhof, vf)
        return out

    def _phid(self, phiHbyA):
        """transonic: phid = interpolate(psi) / interpolate(rho) phiHbyA carries p in the pressure equation, and
        phiHbyA gives up interpolate(psi p) / interpolate(rho) phiHbyA, the same flux at the p of the last iteration."""
        if not self.transonic:
            return None
        ops, th, p0 = self.ops, self.thermo, self.p_offset
        last = getattr(self, "_last_flux", None)
        self._last_flux = None
        if last is not None and phiHbyA is last[0]:
            per_rho = last[2]
        else:
            rhof = last[1] if last is not None else ops.interp(self.rho, self.rho_b)
            per_rho = ops.per(phiHbyA, rhof)
        psip = ops.interp(th.psi * (th.p.internal + p0), {k: v * (th.p.bc[k].value + p0) for k, v in th.psi_b.items()})
        return ops.interp(th.psi, th.psi_b) * per_rho, psip * per_rho

    def _transonic_p(self, phid, lap, divHbyA):
        """fvc::div(phiHbyA) + fvm::div(phid, p) - fvm::laplacian(rhorAUf, p), relaxed as an equation (which makes it
        diagonally dominant even at factor 1). p is stored less p_offset: the offset's convection is a source (relax()
        adds the diagonal's change to both sides, so it needs none)."""
        ops, p, p0 = self.ops, self.p, self.p_offset
        bounded, scheme = self.case.div_scheme("div(phid,p)")
        pEqn = ops.div(phid, p, scheme, bounded=bounded)
        pEqn -= lap
        add_source(pEqn, -divHbyA - p0 * ops.V * ops.surface_integrate(phid))
        a = self.case.relax("p")
        if a:
            pEqn.relax(a)
        return pEqn

    def _phid_flux(self, phid):
        return self.ops.scheme_flux(phid, self.p, None) + phid * self.p_offset

    def _rAUf(self, rAU):
        return self.ops.interp(self.rho * rAU, {k: v * rAU[self.mesh.patch[k].faceCells] for k, v in self.rho_b.items()})

    def _explicit_div_kf(self, Kf, K, Kb, scheme, bounded):
        """Explicit div(phi, Kf) for fixedValue-boundary Kf without materializing an EllMatrix on traced paths."""
        ops = self.ops
        if not (hasattr(K, "space") and hasattr(ops, "e") and scheme in ("upwind", "linear", *fvm.LINEAR_UPWIND)):
            return ops.div(self.phi, Kf, scheme, bounded=bounded).explicit()
        e, phi = ops.e, self.phi
        own = e.side > 0
        phiO = np.where(own, phi, -phi)
        Ko = ops.nb(K)
        if scheme in ("upwind", *fvm.LINEAR_UPWIND):
            if scheme == "LUST":
                wO = 0.75 * e.wown + 0.25 * (phiO >= 0).astype(ops.dtype)
                wS = np.where(own, wO, 1 - wO)
                xf = wS * K[:, None] + (1 - wS) * Ko
            else:
                wS = np.where(own, phiO >= 0, phiO < 0)
                xf = np.where(wS, K[:, None], Ko)
        else:
            wS = np.where(own, e.wown, 1 - e.wown)
            xf = wS * K[:, None] + (1 - wS) * Ko
        bv = ops.bslots(Kb, K)
        ff = np.where(e.internal, phi * xf, np.where(e.boundary, phi * bv, 0))
        if scheme in fvm.LINEAR_UPWIND:
            g, _ = ops.grad(Kf, ops.lu_limit.get(Kf.name))
            up_self = np.where(own, phiO > 0, phiO <= 0)
            ff = ff + ops._lu_flux(K, g, phi, phiO, own, up_self, scheme, None, e.dother, e.dself)
        out = ops.rowsum(ff)
        if bounded:
            out = out - ops.rowsum(phi) * K
        return out

    def energy(self, res):
        """EEqn.H: div(phi, he) + div(phi, K [+ p / rho for e]) - laplacian(alphaEff, he), relaxed and solved, then
        the temperature limits and thermo.correct."""
        ops, th, U = self.ops, self.thermo, self.U
        he, p = th.he, th.p
        th.T.correct_bc()      # the energy patches' updateCoeffs evaluate T's first
        bounded, scheme = self.case.div_scheme(f"div(phi,{he.name})")
        held_here = getattr(he, "grad_held", None) is None
        EEqn, ghe_pair = _div_with_grad(ops, self.phi, he, scheme, bounded)
        work = th.work
        p0 = self.p_offset
        K = 0.5 * _sqr(U.internal, getattr(U, "_active_comps", None)) + ((p.internal + p0) / self.rho if work else 0.0)
        u_act = getattr(U, "_active_comps", None)
        Kb = {k: 0.5 * _sqr(b.value, u_act) + ((p.bc[k].value + p0) / self.rho_b[k] if work else 0.0) for k, b in U.bc.items()}
        Kf = self._Kf
        Kf.internal = K
        for k, b in Kf.bc.items():
            b.value = Kb[k]
        bounded, scheme = self.case.div_scheme(f"div(phi,{Kf.name})")
        EEqn.source = EEqn.source - self._explicit_div_kf(Kf, K, Kb, scheme, bounded)
        a, ab = th.alphaEff(*self.alphat())
        af = ops.interp(a, ab)
        if held_here and ghe_pair is not None:
            he.grad_held = ghe_pair
        try:
            if hasattr(ops, "sub_laplacian"):
                ops.sub_laplacian(EEqn, af, he)
            else:
                EEqn -= ops.laplacian(af, he)
        finally:
            if held_here and ghe_pair is not None:
                he.grad_held = None
        src = self._energy_source(K)
        if src is not None:
            EEqn.source = EEqn.source + ops.V * src
        name = he.name
        if self.time_derivative is not None:      # the final outer corrector solves with the <field>Final controls
            EEqn += self.time_derivative(he)
            name += "Final" * self.final
        EEqn.relax(self.case.relax(name))
        res[he.name] = EEqn.solve(self.case.solver_controls(name))
        for lo, hi in self.he_limits:
            he.internal = np.minimum(np.maximum(he.internal, lo), hi)
            for b in he.bc.values():
                if not b.fixes_value:
                    b.value = np.minimum(np.maximum(b.value, lo), hi)
        th.correct()
        if th.stores_rho:
            self._rho_th = th.rho()

    def _limit_p(self):
        """pressureControl.limit, then the patches."""
        p = self.p
        if self.pMin is not None or self.pMax is not None:
            if self.pMax is not None:
                p.internal = np.minimum(p.internal, self.pMax)
            if self.pMin is not None:
                p.internal = np.maximum(p.internal, self.pMin)
            p.correct_bc()

    def iterate(self):
        res = {}
        self._phase("mom")
        rho0, rho0_b = self.rho, self.rho_b
        UEqn = self.momentum(res)
        if getattr(self.U, "grad_held", None) is not None:
            self.U.grad_held = None
        UEqn.relax(self.case.relax("U"))
        self.solve_momentum(UEqn, res)
        self.energy(res)
        if self.consistent:     # pcEqn.H opens with rho = thermo.rho(), pEqn.H keeps the iteration's density
            self.rho, self.rho_b = self._thermo_rho()
        self.correct_pressure(UEqn, res)
        self._limit_p()
        a = 1.0 if self.transonic else self.case.relax("rho", "fields") or 1.0      # if (!transonic) rho.relax()
        rho, rho_b = self._thermo_rho()
        if a == 1.0:
            self.rho, self.rho_b = rho, rho_b
        else:
            self.rho = rho0 + a * (rho - rho0)
            self.rho_b = {k: rho0_b[k] + a * (v - rho0_b[k]) for k, v in rho_b.items()}
        if self.turb is not None:
            self._phase("turb_asm")
            res.update(self.turb.correct(self.phi, self._solve_turb))
        self.time += 1
        return res


class BuoyantSimpleFoam(RhoSimpleFoam):
    """buoyantSimpleFoam: the pressure equation solves p_rgh = p - rho gh, the buoyancy enters as the face flux phig,
    and the velocity is rebuilt from the faces (no momentum predictor). In a closed domain the pressure level follows
    from the mass the domain started with."""
    pressure = "p_rgh"
    restart_rho = False      # its createFields.H never reads 0/rho

    def __init__(self, case, **kw):
        super().__init__(case, **kw)
        m, ops, th = self.mesh, self.ops, self.thermo
        g = np.asarray([float(t) for t in read_dict(self.case.path / "constant/g")["value"] if t not in "()"])
        f = self.case.path / "constant/hRef"
        hRef = _scalar(read_dict(f)["value"]) if f.exists() else 0.0
        if hRef != 0:
            raise NotImplementedError("buoyantSimpleFoam with a non-zero constant/hRef")
        ghRef = 0.0
        dt = ops.dtype
        self.g = g.astype(dt)
        self.gh = (m.C @ g - ghRef).astype(dt)
        self.gh_b = {k: (m.patch[k].Cf @ g - ghRef).astype(dt) for k in self.rho_b}
        one = {k: np.ones(m.patch[k].size) for k in self.rho_b}
        side = ops.surface(np.ones(m.nInternalFaces), one)      # surface() signs a face value by side; ghf has none
        self.ghf = (side * ops.surface(m.Cf[:m.nInternalFaces] @ g - ghRef, self.gh_b)).astype(dt)
        self._rhof = VolField("rho", m, self.rho, {".*": {"type": "fixedValue", "value": 0.0}})
        self._rho_th = (self.rho, self.rho_b)
        self._set_p_rgh()      # createFields.H: p_rgh = p - rho gh, the file gives its patch conditions only
        self.initialMass = float(np.sum(np.asarray(self.rho, np.float64) * m.V))
        hot = np.zeros(m.nCells, dt)
        if self.pref is not None:      # setReference to the value p_rgh has in pRefCell
            hot[int(np.argmax(self.pref[0]))] = 1.0
        self._hot = hot
        # A closed volume's pressure climbs with its temperature (more than 1000 Pa in buoyantCavity) while p_rgh
        # spans about 1 Pa and only its gradient acts. Single precision keeps that span: p_rgh is held less its
        # reference-cell value and never receives the climb, which p alone carries.
        self.level = self.p_offset != 0 and self.pref is not None
        if self.level:
            p = self.p
            a = float(np.sum(hot * p.internal))
            p.internal = p.internal - a
            for b in p.bc.values():
                b.value = b.value - a

    def state_levels(self, state):
        """In a closed volume the state's p_rgh also lacks the climb its p carries: p - rho gh - p_rgh in the
        reference cell."""
        d = super().state_levels()["p"]
        c = int(np.argmax(self._hot))
        climb = 0.0 if self.level or self.pref is None else float(
            np.float64(state["p"][c]) - np.float64(state["rho"][c]) * np.float64(self.gh[c]) - np.float64(state["p_rgh"][c]))
        return {"p_rgh": d + climb, "p": d}

    def _thermo_p(self):
        p = VolField.read(self.mesh, self.case.path / "0/p")
        p.name = "p"
        p.internal = p.internal - self.p_offset
        for b in p.bc.values():
            b.value = b.value - self.p_offset
        return p

    def _thermo_rho(self):      # heRhoThermo keeps the density of its last correct(), before the pressure changed
        return self._rho_th

    def _energy_source(self, K):
        U, g = self.U.internal, self.g
        return self.rho * (U[:, 0] * g[0] + U[:, 1] * g[1] + U[:, 2] * g[2])

    def fields(self):
        return super().fields() + [self.thermo.p]

    def _set_p_rgh(self):
        p, pt = self.p, self.thermo.p
        p.internal = pt.internal - self.rho * self.gh
        for k, b in p.bc.items():
            b.value = pt.bc[k].value - self.rho_b[k] * self.gh_b[k]

    def _set_p(self, shift=0.0):
        p, pt = self.p, self.thermo.p
        pt.internal = p.internal + self.rho * self.gh + shift
        for k, b in pt.bc.items():
            b.value = p.bc[k].value + self.rho_b[k] * self.gh_b[k] + shift

    momentumPredictor = False      # buoyantSimpleFoam here: U comes from the pressure equation alone

    def _sn(self, f):
        """fvc::snGrad(f), corrected on a non-orthogonal mesh."""
        m, ops = self.mesh, self.ops
        return ops.snGrad(f, ops.grad(f)[0] if m.nonOrthCorrectionVectors.any() else np.zeros((m.nCells, 3), ops.dtype))

    def _rho_field(self):
        rf = self._rhof
        rf.internal = self.rho
        for k, b in rf.bc.items():
            b.value = self.rho_b[k]
        return rf

    def solve_momentum(self, UEqn, res, name="U"):
        """solve(UEqn == reconstruct((-ghf snGrad(rho) - snGrad(p_rgh)) |Sf|)), when the case asks for the predictor."""
        if not self.momentumPredictor:
            return
        ops = self.ops
        src = ops.V[:, None] * ops.reconstruct(-(self.ghf * self._sn(self._rho_field()) + self._sn(self.p)) * ops.magSf)
        add_source(UEqn, src)
        self._phase("U_solve")
        res["U"] = UEqn.solve(self.case.solver_controls(name))
        self._phase("p_asm")
        UEqn.source -= src

    def energy(self, res):
        super().energy(res)
        self._rho_th = self.thermo.rho()

    def correct_pressure(self, UEqn, res, ddt_corr=None, name=None):
        """pEqn.H of buoyantSimpleFoam."""
        ops, m, U, p, th = self.ops, self.mesh, self.U, self.p, self.thermo
        rho, rho_b = self.rho, self.rho_b
        rAU = 1.0 / UEqn.A()
        rhorAUf = self._rAUf(rAU)
        HbyA = rAU[:, None] * UEqn.H()
        HbyAb = {k: HbyA[b.patch.faceCells] if b.assignable else b.value.copy() for k, b in U.bc.items()}
        phig = -rhorAUf * self.ghf * self._sn(self._rho_field()) * ops.magSf
        phiHbyA = ops.flux(rho[:, None] * HbyA, {k: rho_b[k][:, None] * v for k, v in HbyAb.items()}) + phig
        if ddt_corr is not None:
            phiHbyA = phiHbyA + rhorAUf * ddt_corr
        for n, b in p.bc.items():                                          # constrainPressure
            if isinstance(b, FixedFluxPressure):
                b.set_flux_gradient(ops.patch_flux(phiHbyA, n), U, rAU, rho_b[n])
        alpha, p0, pb0 = self._before_relax_p()
        for n in range(self.nNonOrth, -1, -1):
            pEqn = ops.laplacian(rhorAUf, p)
            add_source(pEqn, ops.V * ops.surface_integrate(phiHbyA))
            self._p_ddt(pEqn)
            if self.pref is not None:
                M = getattr(pEqn, "M", pEqn)
                add_source(pEqn, M.diag * self._hot * p.internal)
                M.diag = M.diag * self.pref[0]
            r = pEqn.solve(self.case.solver_controls(name if name and not n else self.pressure), symmetric=True)
            res.setdefault(self.pressure, r)
        self.phi = phiHbyA - pEqn.flux()
        self._relax_p(p0, pb0, alpha)
        flux = pEqn.flux()             # fvMatrix::flux() reads the field: the corrector sees the relaxed p_rgh
        U.internal[:] = HbyA + rAU[:, None] * ops.reconstruct(phig - flux, rhorAUf)
        U.internal[:, ~m.solutionD] = 0.0
        U.correct_bc()
        self._set_p()
        if self.pref is not None:      # closed volume: the level that holds the initial mass
            V, pt = m.V, th.p
            shift = (self.initialMass - np.sum(th.psi * (pt.internal + self.p_offset) * V)) / np.sum(th.psi * V)
            self._set_p(shift)
            self._level_p_rgh()

    def _level_p_rgh(self):
        """A closed volume's p_rgh = p - rho gh once p has its level."""
        if not self.level:
            self._set_p_rgh()

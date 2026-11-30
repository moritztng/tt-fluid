"""Steady compressible SIMPLE (OpenFOAM's rhoSimpleFoam) on the operators and the pressure corrector of simple.py.

An iteration is the momentum equation with the mass flux, the energy equation in e or h, thermo.correct, the pressure
equation with rho rAU as its diffusivity, and the density from psi p.
"""
import numpy as np

from . import fvc, supported
from .fields import REGISTRY, VolField
from .foamio import read_dict, read_field
from .simple import SimpleFoam, _scalar
from .thermo import Thermo


def _sqr(v):
    return v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2


class RhoSimpleFoam(SimpleFoam):
    def __init__(self, case, **kw):
        if kw.get("backend", "face") != "ell":      # the case families here limit a gradient, which FaceOps cannot
            raise NotImplementedError("rhoSimpleFoam runs on backend='ell'")
        # p_offset: the pressure field holds p - p_offset (a gauge pressure), which keeps single precision's digits
        # for the variation instead of the level. The thermo and the pressure work add it back.
        self.p_offset = float(kw.pop("p_offset", 0.0))
        super().__init__(case, **kw)
        self.thermo.he.flux = self.thermo.T.flux
        if self.turb is not None:      # EddyDiffusivity: Prt of the RAS dictionary, the wall function's own
            from .turbulence import _ras_dict
            self.Prt = _scalar(_ras_dict(self.case.path).get("Prt", 1.0))
            a = VolField.read(self.mesh, self.case.path / "0/alphat",
                              registry={"compressible::alphatWallFunction": REGISTRY["calculated"]})
            self.Prt_b = {k: _scalar(b.entry.get("Prt", 0.85)) if b.entry["type"] != "calculated" else self.Prt
                          for k, b in a.bc.items()}
        # the explicit convection of K (or K + p / rho) goes through a field with fixedValue patches
        self._Kf = VolField("Ekp" if self.thermo.energy == "e" else "K", self.mesh, np.zeros(self.mesh.nCells, self.ops.dtype),
                            {".*": {"type": "fixedValue", "value": 0.0}})
        alg = self.case.solution["SIMPLE"]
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
        self.thermo = th = Thermo(self.case.path, self.mesh, self.p)
        if self.p_offset:
            th.p_offset = self.p_offset
            self.p.internal = self.p.internal - self.p_offset
            for k, b in self.p.bc.items():      # only conditions whose level is their value or reference value
                if b.entry["type"] not in ("fixedValue", "zeroGradient", "freestreamPressure", "inletOutlet", "calculated"):
                    raise NotImplementedError(f"p_offset with a {b.entry['type']} patch ({k})")
                b.value = b.value - self.p_offset
                if hasattr(b, "ref"):
                    b.ref = b.ref - self.p_offset
        for f in (self.p, th.T):
            f.internal = f.internal.astype(dtype)
        th.init()
        self.rho, self.rho_b = th.rho()
        f = self.case.path / "0/rho"      # createFields.H: READ_IF_PRESENT, the relaxed density of a restart
        if f.exists():
            d = read_field(f)
            self.rho = np.broadcast_to(np.asarray(d["internal"], dtype), self.rho.shape).copy()
            for k, parts in {**{k: [(k, 0)] for k in self.rho_b}, **self.mesh.merged}.items():
                if k in self.rho_b:
                    self.rho_b[k] = np.concatenate([np.broadcast_to(np.asarray(
                        d["boundary"][n]["value"], dtype), (self.mesh.patch[k].size if len(parts) == 1 else s,))
                        for n, s in parts])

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
        if self.turb is None:
            return None, None
        nut = self.turb.nut
        return (self.rho * nut.internal / self.Prt,
                {k: self.rho_b[k] * b.value / self.Prt_b[k] for k, b in nut.bc.items()})

    def _create_phi(self):      # compressibleCreatePhi.H: interpolate(rho U) & Sf
        return self.ops.flux(self.rho[:, None] * self.U.internal,
                             {k: self.rho_b[k][:, None] * v for k, v in fvc.boundary_values(self.U).items()})

    def _nuEff(self):
        """rho nuEff with nu = mu / rho, as the momentum equation's diffusivity: (face, cell, patch) values."""
        th = self.thermo
        cells = th.mu / self.rho
        patches = {k: v / self.rho_b[k] for k, v in th.mu_b.items()}
        if self.turb is not None:
            nut = self.turb.nut
            cells, patches = nut.internal + cells, {k: nut.bc[k].value + v for k, v in patches.items()}
        cells, patches = self.rho * cells, {k: self.rho_b[k] * v for k, v in patches.items()}
        return self.ops.interp(cells, patches), cells, patches

    def _flux(self, v, vb):
        return self.ops.interp(self.rho, self.rho_b) * self.ops.flux(v, vb)

    def _rAUf(self, rAU):
        return self.ops.interp(self.rho * rAU, {k: v * rAU[self.mesh.patch[k].faceCells] for k, v in self.rho_b.items()})

    def energy(self, res):
        """EEqn.H: div(phi, he) + div(phi, K [+ p / rho for e]) - laplacian(alphaEff, he), relaxed and solved, then
        the temperature limits and thermo.correct."""
        ops, th, U, p = self.ops, self.thermo, self.U, self.p
        he = th.he
        th.T.correct_bc()      # the energy patches' updateCoeffs evaluate T's first
        bounded, scheme = self.case.div_scheme(f"div(phi,{he.name})")
        EEqn = ops.div(self.phi, he, scheme, bounded=bounded)
        work = th.work
        p0 = self.p_offset
        K = 0.5 * _sqr(U.internal) + ((p.internal + p0) / self.rho if work else 0.0)
        Kb = {k: 0.5 * _sqr(b.value) + ((p.bc[k].value + p0) / self.rho_b[k] if work else 0.0) for k, b in U.bc.items()}
        Kf = self._Kf
        Kf.internal = K
        for k, b in Kf.bc.items():
            b.value = Kb[k]
        bounded, scheme = self.case.div_scheme(f"div(phi,{Kf.name})")
        EEqn.source = EEqn.source - ops.div(self.phi, Kf, scheme, bounded=bounded).explicit()
        a, ab = th.alphaEff(*self.alphat())
        EEqn -= ops.laplacian(ops.interp(a, ab), he)
        EEqn.relax(self.case.relax(he.name))
        res[he.name] = EEqn.solve(self.case.solver_controls(he.name))
        for lo, hi in self.he_limits:
            he.internal = np.minimum(np.maximum(he.internal, lo), hi)
            for b in he.bc.values():
                if not b.fixes_value:
                    b.value = np.minimum(np.maximum(b.value, lo), hi)
        th.correct()

    def iterate(self):
        res = {}
        rho0, rho0_b = self.rho, self.rho_b
        UEqn = self.momentum(res)
        UEqn.relax(self.case.relax("U"))
        self.solve_momentum(UEqn, res)
        self.energy(res)
        self.correct_pressure(UEqn, res)
        p = self.p
        if self.pMin is not None or self.pMax is not None:      # pressureControl.limit, then the patches
            if self.pMax is not None:
                p.internal = np.minimum(p.internal, self.pMax)
            if self.pMin is not None:
                p.internal = np.maximum(p.internal, self.pMin)
            p.correct_bc()
        a = self.case.relax("rho", "fields") or 1.0
        rho, rho_b = self.thermo.rho()
        self.rho = rho0 + a * (rho - rho0)
        self.rho_b = {k: rho0_b[k] + a * (v - rho0_b[k]) for k, v in rho_b.items()}
        if self.turb is not None:
            res.update(self.turb.correct(self.phi, self._solve_turb))
        self.time += 1
        return res

"""The thermophysical model of a single gas: OpenFOAM's hePsiThermo with pureMixture and perfectGas.

The energy variable he is the sensible internal energy e or the sensible enthalpy h. With a constant heat capacity it
is linear in T, so thermo.correct() is arithmetic per cell: T from he, the compressibility psi = 1 / (R T), and the
transport properties.
"""
from pathlib import Path

import numpy as np

from . import supported
from .fields import VolField
from .foamio import FoamDict, read_dict

# OpenFOAM's thermodynamic constants: RR = 1e3 NA k [J/(kmol K)] from its SI table (etc/controlDict), and Tstd [K]
RR, TSTD = 1e3 * 6.0221417930e+23 * 1.38065e-23, 298.15
HE_KEYS = ("value", "inletValue", "outletValue", "freestreamValue")     # patch entries that hold a temperature


def _num(d, key, default=None):
    v = d.get(key, default)
    return float(v[0] if isinstance(v, list) else v)


class Thermo:
    """constant/thermophysicalProperties on a mesh: the fields T and he with their patches, and psi, mu, alpha as
    cell arrays with patch dictionaries. `p` is the solver's pressure field."""

    def __init__(self, case, mesh, p):
        d = read_dict(Path(case) / "constant/thermophysicalProperties")
        supported.check_thermo(case, d)
        mix = d["mixture"]
        self.R = RR / _num(mix["specie"], "molWeight")
        td, tr = mix["thermodynamics"], mix["transport"]
        self.Tref = _num(td, "Tref", TSTD)
        if d["thermoType"]["thermo"][0] == "eConst":      # Es = Cv (T - Tref) + Eref, Hs = Es + R T
            self.Cv = _num(td, "Cv")
            self.Cp = self.Cv + self.R
            self._he0 = _num(td, "Eref", 0.0) - self.Cv * self.Tref
        else:                                              # hConst: Hs = Cp (T - Tref) + Href, Es = Hs - R T
            self.Cp = _num(td, "Cp")
            self.Cv = self.Cp - self.R
            self._he0 = _num(td, "Href", 0.0) - self.Cp * self.Tref
        self.gamma = self.Cp / (self.Cp - self.R)
        self.sutherland = d["thermoType"]["transport"][0] == "sutherland"
        if self.sutherland:      # mu = As sqrt(T) / (1 + Ts / T), kappa by the modified Eucken relation
            self.As, self.Ts = _num(tr, "As"), _num(tr, "Ts")
        else:
            self.mu0, self.rPr = _num(tr, "mu"), 1.0 / _num(tr, "Pr")
        # heRhoThermo stores the density of its last correct(); hePsiThermo's rho() is psi p of the current pressure
        self.stores_rho = d["thermoType"]["type"][0] == "heRhoThermo"
        self.energy = "e" if d["thermoType"]["energy"][0] == "sensibleInternalEnergy" else "h"
        self.Cpv = self.Cv if self.energy == "e" else self.Cp
        self._rR = 1.0 / self.R
        self._rCpv = 1.0 / self.Cpv
        self._T0 = -self._he0 / self.Cpv
        self._alpha0 = None if self.sutherland else self.mu0 * self.rPr
        self.work = self.energy == "e"      # the e equation carries the pressure work: div(phi, K + p / rho)
        self.p = p
        self.p_offset = 0.0      # the solver's: p holds the pressure less this
        self.T = VolField.read(mesh, Path(case) / "0/T")
        self.T.name = "T"

    def init(self):
        """heThermo::init once T has the solver's scalar type: he from T in the cells and on every patch. he's
        patches follow T's (fixedEnergy, gradientEnergy, mixedEnergy): the same condition with its temperatures
        mapped to he and its gradient scaled by Cpv."""
        T = self.T
        entries = FoamDict()
        entries.patterns = list(getattr(T.entries, "patterns", []))
        for k, e in T.entries.items():
            e = dict(e)
            for key in HE_KEYS:
                if e.get(key) is not None:
                    e[key] = self.he_of(np.asarray(e[key], float))
            if e.get("gradient") is not None:
                e["gradient"] = self.Cpv * np.asarray(e["gradient"], float)
            entries[k] = e
        self.he = VolField(self.energy, T.mesh, self.he_of(T.internal), entries)
        if not self.sutherland:      # const transport: set once
            self.mu = self.mu0 + 0.0 * T.internal
            self.mu_b = {k: self.mu0 + 0.0 * b.value for k, b in T.bc.items()}
            self.alpha, self.alpha_b = self.mu * self.rPr, {k: v * self.rPr for k, v in self.mu_b.items()}
        for k, b in self.he.bc.items():
            b.value = self.he_of(T.bc[k].value)
        self.correct(update_T=False)

    def he_of(self, T):
        """The sensible energy at T. Both hConst and eConst are Cpv T + a constant in either energy variable,
        since Hs - Es = p / rho = R T for a perfect gas."""
        return self.Cpv * T + self._he0

    def T_of(self, he):
        """The inverse of he_of (OpenFOAM's Newton iteration, which a linear he ends in one step)."""
        return he * self._rCpv + self._T0

    def correct(self, update_T=True):
        """hePsiThermo::calculate. In the cells T follows he. A patch where T fixes its value sets he from T as the
        patch last evaluated it; every other patch takes T from he."""
        T, he = self.T, self.he
        if update_T:
            T.internal = self.T_of(he.internal)
            for k, b in T.bc.items():
                if b.fixes_value:
                    he.bc[k].value = self.he_of(b.value)
                else:
                    b.value = self.T_of(he.bc[k].value)
        self.psi = self._rR / T.internal
        self.psi_b = {k: self._rR / b.value for k, b in T.bc.items()}
        if self.sutherland:
            mu = lambda t: (self.As * t * np.sqrt(t)) / (t + self.Ts)
            f = self.Cv * (1.32 + 1.77 * self.R / self.Cv) / self.Cp      # alphah = kappa / Cp, kappa = mu Cv (1.32 + 1.77 R / Cv)
            self.mu, self.mu_b = mu(T.internal), {k: mu(b.value) for k, b in T.bc.items()}
            self.alpha, self.alpha_b = f * self.mu, {k: f * v for k, v in self.mu_b.items()}

    def rho(self):
        """psi p in the cells and on the patches."""
        p0 = self.p_offset
        return self.psi * (self.p.internal + p0), {k: v * (self.p.bc[k].value + p0) for k, v in self.psi_b.items()}

    def alphaEff(self, alphat=None, alphat_b=None):
        """CpByCpv (alpha + alphat), alpha = kappa / Cp (mu / Pr for const transport): the diffusivity of he (cells, patches)."""
        f = self.gamma if self.energy == "e" else 1.0
        if alphat is not None:
            if not self.sutherland:
                a0 = self._alpha0
                a = a0 + alphat
                ab = {k: a0 + alphat_b[k] for k in alphat_b}
            else:
                a = self.alpha + alphat
                ab = {k: self.alpha_b[k] + alphat_b[k] for k in self.alpha_b}
        else:
            a, ab = self.alpha, dict(self.alpha_b)
        if f == 1.0:
            return a, ab
        return f * a, {k: f * v for k, v in ab.items()}

"""rhoSimpleFoam against OpenFOAM v2412: one iteration of aerofoilNACA0012 (Mach 0.72, kOmegaSST, energy in e) from
OpenFOAM's own iteration 20 to its iteration 21, both sides at 1e-14 linear tolerances (tests/data/aerofoilNACA0012 is
the tutorial with those tolerances and OpenFOAM's iteration-20 fields as 0/). Two broken arms show the gate can fail."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import forces, rho_simple, thermo
from ttfluid.solver.foamio import read_field
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "aerofoilNACA0012"
BAR = 1e-9


def _step(arm=None, monkeypatch=None):
    if arm == "RR":       # the common 8314 J/(kmol K) in place of OpenFOAM's RR: a thermo.py gas-constant slip
        monkeypatch.setattr(thermo, "RR", 8314.0)
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_simple.RhoSimpleFoam)
    # A continuing OpenFOAM run keeps nut's patch values of the last correctNut. A restart recomputes them from a
    # patch gradient taken before the first evaluate, which differs on 12 freestream faces: take the file's.
    d = read_field(CASE / "0/nut")
    for name, bc in s.turb.nut.bc.items():
        parts = [q for q, _ in s.mesh.merged[name]] if name in s.mesh.merged else [name]
        v = np.concatenate([np.atleast_1d(np.asarray(d["boundary"][q]["value"], float)) for q in parts])
        bc.value = np.broadcast_to(v, bc.value.shape).copy()
    if arm == "Prt":      # the turbulent Prandtl number of the tutorial is the default 1
        s.Prt = 0.85
    if arm == "work":     # the energy equation without its pressure work: div(phi, K) instead of div(phi, K + p / rho)
        monkeypatch.setattr(s.thermo, "work", False)
    s.iterate()
    ref = np.load(DATA / "aerofoilNACA0012_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal, "e": s.thermo.he.internal, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal, "alphat": s.alphat()[0]}
    err = {}
    for name, v in got.items():
        r = ref[name]
        if name == "U":      # the mesh is one cell thick in y
            v, r = v[:, [0, 2]], r[:, [0, 2]]
        err[name] = np.abs(v - r).max() / (np.ptp(r) if name == "p" else np.abs(r).max())
    return err


def test_one_iteration_matches_openfoam():
    err = _step()
    assert max(err.values()) < BAR, err


@pytest.mark.parametrize("arm,field,least", [("Prt", "e", 1e-5), ("work", "e", 1e-3), ("RR", "e", 1e-5)])
def test_a_wrong_energy_equation_fails_the_bar(monkeypatch, arm, field, least):
    err = _step(arm, monkeypatch)
    assert err[field] > least, err


def _coeffs(s):
    return forces.solver_coeffs(s, ["aerofoil"], (0.25, 0, 0), magUInf=250.0, lRef=1.0, Aref=1.0, rhoInf=1.1663)


def test_force_coefficients_of_a_state_match_openfoam():
    """forceCoeffs of OpenFOAM's iteration-20 fields (rhoSimpleFoam -postProcess, `rho rho`): Cd to 1e-9 relative.
    Cl is zero by symmetry there (OpenFOAM: -1.3e-14). Without the wall shear stress the drag is 13 % off."""
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    c = _coeffs(s)
    assert c["Cd"] == pytest.approx(1.7103069899660813e-03, rel=1e-9)
    assert abs(c["Cl"]) < 1e-11
    s.thermo.mu_b = {k: 0.0 * v for k, v in s.thermo.mu_b.items()}
    assert abs(_coeffs(s)["Cd"] / 1.7103069899660813e-03 - 1) > 0.01


def test_the_volumetric_flux_is_finite_on_a_mesh_with_unused_slots():
    """A cell with fewer faces than the widest one has unused slots, where a mass flux and an interpolated density
    are both 0. ops.per leaves them 0; the plain quotient is 0 / 0 there and the row sum is not finite."""
    from ttfluid.solver.mesh import Mesh
    from ttfluid.solver.ops import EllOps
    ops = EllOps(Mesh(DATA / "pipeCyclic"))
    assert ops.e.padding > 0.1
    n = ops.e.nCells
    rho = 1.0 + 0.1 * np.sin(np.arange(n))
    U = np.stack([np.cos(np.arange(n)), np.zeros(n), np.ones(n)], 1)
    rhof = ops.interp(rho)
    phi = rhof * ops.flux(U, ops.cells_on(U))
    got = ops.surface_integrate(ops.per(phi, rhof))
    assert np.allclose(got, ops.surface_integrate(ops.flux(U, ops.cells_on(U))), rtol=0, atol=1e-12 * np.abs(got).max())
    with np.errstate(invalid="ignore"):
        assert not np.isfinite(ops.surface_integrate(phi / rhof)).all()


def test_single_precision_holds_the_pressure_less_its_level():
    """float32 keeps p less the mean of 0/p: the state follows float64 closer than with the absolute pressure, and
    the force coefficients and a loaded device state see the absolute pressure again."""
    def run(**kw):
        s = open_case(CASE, backend="ell", log=lambda *a, **k: None, **kw)
        for _ in range(3):
            s.iterate()
        return s
    ref, gauge, absolute = run(), run(dtype=np.float32), run(dtype=np.float32, p_offset=0.0)
    level = ref.device_level(CASE)
    assert 9e4 < level < 1.1e5 and gauge.p_offset == level and ref.p_offset == 0 and ref.state_levels() == {"p": level}
    err = lambda s: np.abs(s.p.internal + s.p_offset - ref.p.internal).max() / np.ptp(ref.p.internal)
    assert err(gauge) < 0.5 * err(absolute), (err(gauge), err(absolute))
    cd = lambda s: _coeffs(s)["Cd"]
    assert abs(cd(gauge) - cd(ref)) < 1e-2 * abs(cd(ref)), (cd(gauge), cd(ref))

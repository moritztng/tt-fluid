"""rhoPimpleFoam against OpenFOAM v2412: two time steps of the tutorial RAS/cavity (kOmegaSST, energy in h, Euler, two
PISO correctors) from OpenFOAM's own state at 0.5 s, both sides at 1e-14 linear tolerances (tests/data/rhoPimpleCavity is
the tutorial with those tolerances and that state as 0/). OpenFOAM against itself with another preconditioner in the
pressure solve differs after two steps by U 9.4e-10, k 2.0e-9, rho 1.5e-11 and 3.3e-5 of the pressure's 0.06 Pa range,
so the bar is five to ten times that. Broken arms show the gate can fail."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_pimple
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "rhoPimpleCavity"
BAR = {"U": 1e-8, "h": 1e-8, "T": 1e-8, "rho": 1e-10, "k": 1e-8, "omega": 1e-8, "nut": 1e-8, "p": 2.5e-4, "dpdt": 1e-2}


def _steps(n=2, arm=None):
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_pimple.RhoPimpleFoam)
    if arm == "dpdt":       # the enthalpy equation without the pressure's time derivative
        type(s).dpdt = property(lambda self: 0.0, lambda self, v: None)
    if arm == "psi":        # the pressure equation without psi ddt(p): incompressible in the correction
        s._p_ddt = lambda pEqn: None
    if arm == "K":          # the kinetic energy's time derivative against the K of the state the run started from
        s.steps = 1.0
    try:
        for _ in range(n):
            s.step()
    finally:
        if arm == "dpdt":
            del type(s).dpdt
    ref = np.load(DATA / "rhoPimpleCavity_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal, "h": s.thermo.he.internal, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal, "dpdt": s.dpdt}
    err = {}
    for name, v in got.items():
        r = ref[f"{name}_{n}"]
        if name == "U":      # the mesh is one cell thick in z
            v, r = v[:, :2], r[:, :2]
        err[name] = np.abs(v - r).max() / (np.ptp(r) if name == "p" else np.abs(r).max())
    return err


@pytest.mark.parametrize("n", [1, 2])
def test_time_steps_match_openfoam(n):
    err = _steps(n)
    assert all(err[k] < BAR[k] for k in BAR), err


@pytest.mark.parametrize("arm,field", [("dpdt", "h"), ("psi", "p"), ("K", "h")])
def test_a_wrong_equation_fails_the_bar(arm, field):
    err = _steps(2, arm)
    assert err[field] > 10 * BAR[field], err



def _steps_e(tmp_path, n, arm=None):
    """The same cavity with the energy in e (sensibleInternalEnergy, div(phi,e) and div(phiv,p) Gauss linear), from
    OpenFOAM's 0.5 s state of that run (tests/data/rhoPimpleCavityE/0)."""
    import shutil
    case = tmp_path / "cavity"
    shutil.copytree(CASE, case)
    shutil.rmtree(case / "0")
    shutil.copytree(DATA / "rhoPimpleCavityE" / "0", case / "0")
    for f, a, b in (("constant/thermophysicalProperties", "sensibleEnthalpy", "sensibleInternalEnergy"),
                    ("system/fvSchemes", "div(phi,h) ", "div(phiv,p) Gauss linear;\n    div(phi,e) "),
                    ("system/fvSolution", "(U|h|R", "(U|e|R")):
        t = (case / f).read_text()
        assert a in t
        (case / f).write_text(t.replace(a, b))
    s = open_case(case, backend="ell", log=lambda *a, **k: None)
    if arm == "work":       # the e equation without the pressure work
        s._work = False
        s.dpdt = 0 * s.dpdt
    for _ in range(n):
        s.step()
    ref = np.load(DATA / "rhoPimpleCavityE_v2412.npz")
    got = {"U": s.U.internal[:, :2], "e": s.thermo.he.internal, "rho": s.rho, "k": s.turb.k.internal}
    return {name: np.abs(v - ref[f"{name}_{n}"][:, :2] if name == "U" else v - ref[f"{name}_{n}"]).max()
            / np.abs(ref[f"{name}_{n}"]).max() for name, v in got.items()}


def test_energy_in_e_matches_openfoam(tmp_path):
    """One step: e is solved before the pressure and reads OpenFOAM to round-off. Two steps: OpenFOAM against itself
    with another pressure preconditioner differs e 1.5e-9 and rho 6.0e-10 (the work term carries p = 1e5 Pa times the
    divergence of a velocity good to 1e-9)."""
    one, two = _steps_e(tmp_path / "a", 1), _steps_e(tmp_path / "b", 2)
    assert one["e"] < 1e-12 and one["U"] < 1e-8 and one["k"] < 1e-8, one
    assert two["e"] < 2e-8 and two["rho"] < 1e-8 and two["U"] < 1e-8, two


def test_e_without_the_pressure_work_fails(tmp_path):
    err = _steps_e(tmp_path, 1, "work")
    assert err["e"] > 1e-10, err


NACA_BAR = 1e-10


def _naca(tmp_path, n=2, arm=None):
    """The tutorial RAS/aerofoilNACA0012 of rhoPimpleFoam (Mach 0.58, kOmegaSST, energy in e, one non-orthogonal
    corrector, freestream patches and a waveTransmissive outlet) on rhoSimpleFoam's test mesh, from OpenFOAM's own
    state at 0.01 s (tests/data/rhoPimpleNaca/0), every linear solve at 1e-14 on both sides."""
    import shutil
    case = tmp_path / "naca"
    shutil.copytree(DATA / "rhoPimpleNaca", case)
    (case / "constant/polyMesh").symlink_to(DATA / "aerofoilNACA0012/constant/polyMesh")
    if arm == "wave":       # the outlet as the inlet's freestreamPressure: it reflects
        t = (case / "0/p").read_text()
        assert "waveTransmissive" in t
        (case / "0/p").write_text(t.replace("waveTransmissive", "freestreamPressure").replace(
            "fieldInf", "freestreamValue uniform 1e5; // "))
    s = open_case(case, backend="ell", log=lambda *a, **k: None)
    if arm == "coupling":   # ddtCorr kept on the freestream patches, where the velocity is a mixed condition
        s._ddt_coupling = lambda corr, phi: 1.0 - np.minimum(np.abs(corr) / (np.abs(phi) + 1e-15), 1.0)
    if arm == "alphat":     # alphat with the density rhoEqn has just moved, not the one correctNut stored it with
        s.alphat = lambda: rho_pimple.RhoSimpleFoam.alphat(s)
    for _ in range(n):
        s.step()
    ref = np.load(DATA / "rhoPimpleNaca_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "e": s.thermo.he.internal, "T": s.thermo.T.internal,
           "rho": s.rho, "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal}
    err = {}
    for name, v in got.items():
        if f"{name}_{n}" in ref:
            r = ref[f"{name}_{n}"]
            err[name] = np.abs(v - r).max() / (np.ptp(r) if name == "p" else np.abs(r).max())
    return err


@pytest.mark.parametrize("n", [1, 2])
def test_aerofoil_steps_match_openfoam(tmp_path, n):
    """OpenFOAM against itself with other linear solvers differs by at most 1.2e-11 over three steps here (p 2e-12,
    e 1e-12); the host reads it to 6e-12, so the bar is 1e-10."""
    err = _naca(tmp_path, n)
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("arm,field", [("coupling", "p"), ("alphat", "e"), ("wave", "p")])
def test_aerofoil_with_a_wrong_term_fails_the_bar(tmp_path, arm, field):
    err = _naca(tmp_path, 1, arm)
    assert err[field] > 10 * NACA_BAR, err


def test_the_support_check_names_what_the_solver_refuses(tmp_path):
    """The census and `refusals` read the same list as the constructor: a case as shipped has none, and
    `consistent yes` is named (it is refused by RhoPimpleFoam too)."""
    import shutil
    from ttfluid.solver import supported
    assert supported.rho_pimple_refusals(CASE) == []
    case = tmp_path / "cavity"
    shutil.copytree(CASE, case)
    t = (case / "system/fvSolution").read_text()
    assert "nCorrectors" in t
    (case / "system/fvSolution").write_text(t.replace("nCorrectors", "consistent yes;\n    nCorrectors", 1))
    assert [r[1:3] for r in supported.rho_pimple_refusals(case)] == [("PIMPLE consistent", "yes")]
    with pytest.raises(NotImplementedError, match="consistent"):
        open_case(case, backend="ell", log=lambda *a, **k: None)


def _les(arm=None):
    """The tutorial LES/pitzDaily of rhoPimpleFoam (12,225 cells, kEqn, three outer correctors, fixed-temperature
    walls with a zeroGradient alphat, waveTransmissive outlet) in the part of it the solver has: Euler for backward,
    div(phi,e) limitedLinear for LUST, hConst for eConst and a fixedValue inlet for turbulentInlet. Two steps from
    OpenFOAM's own state at 0.002 s (tests/data/rhoPimpleLes), every linear solve at 1e-14 on both sides."""
    s = open_case(DATA / "rhoPimpleLes", backend="ell", log=lambda *a, **k: None)
    if arm == "rho":        # the k equation per unit mass, as the incompressible solver has it
        s.turb.rhow = lambda x: x
    if arm == "alphat":     # alphat's zeroGradient walls read as wall functions
        s._alphat_zg = []
    if arm == "K":          # the first step's old kinetic energy taken anew in every outer corrector
        source = s._energy_source
        s._energy_source = lambda K: (setattr(s, "_Kfirst", None), source(K))[1]
    for _ in range(2):
        s.step()
    ref = np.load(DATA / "rhoPimpleLes_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "e": s.thermo.he.internal, "rho": s.rho,
           "k": s.turb.k.internal, "nut": s.turb.nut.internal}
    return {name: np.abs(v - ref[f"{name}_2"]).max() / (np.ptp(ref["p_2"]) if name == "p" else np.abs(ref[f"{name}_2"]).max())
            for name, v in got.items()}


def test_les_steps_match_openfoam():
    """OpenFOAM against itself with other linear solvers: at most 1.1e-12 (p); the host reads it to 2e-12."""
    err = _les()
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("arm,field", [("rho", "k"), ("alphat", "e"), ("K", "e")])
def test_les_with_a_wrong_term_fails_the_bar(arm, field):
    err = _les(arm)
    assert err[field] > 100 * NACA_BAR, err

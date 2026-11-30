"""rhoPimpleFoam against OpenFOAM v2412: two time steps of the tutorial RAS/cavity (kOmegaSST, energy in h, Euler, two
PISO correctors) from OpenFOAM's own state at 0.5 s, both sides at 1e-14 linear tolerances (tests/data/rhoPimpleCavity is
the tutorial with those tolerances and that state as 0/). OpenFOAM against itself with another preconditioner in the
pressure solve differs after two steps by U 9.4e-10, k 2.0e-9, rho 1.5e-11 and 3.3e-5 of the pressure's 0.06 Pa range,
so the bar is five to ten times that. Broken arms show the gate can fail."""
import shutil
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
    `transonic yes` is named (it is refused by RhoPimpleFoam too)."""
    import shutil
    from ttfluid.solver import supported
    assert supported.rho_pimple_refusals(CASE) == []
    case = tmp_path / "cavity"
    shutil.copytree(CASE, case)
    t = (case / "system/fvSolution").read_text()
    assert "nCorrectors" in t
    (case / "system/fvSolution").write_text(t.replace("nCorrectors", "transonic yes;\n    nCorrectors", 1))
    assert [r[1:3] for r in supported.rho_pimple_refusals(case)] == [("PIMPLE transonic", "yes")]
    with pytest.raises(NotImplementedError, match="transonic"):
        open_case(case, backend="ell", log=lambda *a, **k: None)


def _les(arm=None, shipped=None, tmp=None):
    """The tutorial LES/pitzDaily of rhoPimpleFoam (12,225 cells, kEqn, three outer correctors, fixed-temperature
    walls with a zeroGradient alphat, waveTransmissive outlet) in the part of it the solver has: Euler for backward,
    div(phi,e) limitedLinear for LUST, hConst for eConst and a fixedValue inlet for turbulentInlet. Two steps from
    OpenFOAM's own state at 0.002 s (tests/data/rhoPimpleLes), every linear solve at 1e-14 on both sides."""
    case, npz = DATA / "rhoPimpleLes", "rhoPimpleLes_v2412.npz"
    steps = 3 if shipped and "backward" in shipped else 2
    cons = bool(shipped) and "consistent" in shipped
    if shipped is not None:      # the tutorial's own eConst, LUST on e and backward put back (references: the first two, all three)
        case, npz = tmp / "case", "rhoPimpleLesC_v2412.npz" if cons else "rhoPimpleLesB_v2412.npz" if steps == 3 else "rhoPimpleLesS_v2412.npz"
        shutil.copytree(DATA / "rhoPimpleLes", case, symlinks=True)
        for f, old, new, on in (("system/fvSchemes", "div(phi,e) Gauss limitedLinear 1;", "div(phi,e) Gauss LUST grad(e);", "LUST"),
                                ("constant/thermophysicalProperties", "hConst", "eConst", "eConst"),
                                ("constant/thermophysicalProperties", "Cp 999.7;", "Cv 712;", "eConst"),
                                ("system/fvSchemes", "default Euler;", "default backward;", "backward"),
                                ("system/fvSolution", "nOuterCorrectors 3;", "nOuterCorrectors 3; consistent yes;", "consistent"),
                                ("0/U", "type            fixedValue;\n        value           uniform (10 0 0);",
                                 "type turbulentInlet; fluctuationScale (0.02 0.01 0.01); referenceField uniform (10 0 0);"
                                 " alpha 0.1;\n        value uniform (10 0 0);", "turbulentInlet")):
            t = (case / f).read_text()
            assert old in t or on not in shipped, (f, old)
            (case / f).write_text(t.replace(old, new) if on in shipped else t)
    rho_pimple.RhoPimpleFoam.draws_at_start = arm == "draw"      # the inlet drawn before the first step, as pimpleFoam does
    try:
        s = open_case(case, backend="ell", log=lambda *a, **k: None)
    finally:
        rho_pimple.RhoPimpleFoam.draws_at_start = False
    if arm == "rho":        # the k equation per unit mass, as the incompressible solver has it
        s.turb.rhow = lambda x: x
    if arm == "alphat":     # alphat's zeroGradient walls read as wall functions
        s._alphat_zg = []
    if arm == "K":          # the first step's old kinetic energy taken anew in every outer corrector
        source = s._energy_source
        s._energy_source = lambda K: (setattr(s, "_Kfirst", None), source(K))[1]
    K_start, before = s._K.copy(), s.before_momentum

    def wrong(rDeltaT):
        before(rDeltaT)
        if arm == "wave":       # the outlet's waveTransmissive with Euler's weights
            for b in s.p.bc.values():
                b.backward = False
        if arm == "K00" and s.time == 1:      # the second step's K before the old one as the K the run began with
            s._K00 = K_start
    if arm in ("wave", "K00"):
        s.before_momentum = wrong
    if arm == "simple":     # the pressure corrector without SIMPLEC's rAtU
        s.consistent = False
    if arm == "level":      # the fields before the old level without their density
        s._level00 = lambda x: x
    for _ in range(steps):
        s.step()
    if arm == "holders":
        return s
    ref = {k[:-2]: v for k, v in np.load(DATA / npz).items() if k.endswith(f"_{steps}")}
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "e": s.thermo.he.internal, "rho": s.rho,
           "k": s.turb.k.internal, "nut": s.turb.nut.internal}
    return {name: np.abs(v - ref[name]).max() / (np.ptp(ref["p"]) if name == "p" else np.abs(ref[name]).max())
            for name, v in got.items()}


def test_les_steps_match_openfoam():
    """OpenFOAM against itself with other linear solvers: at most 1.1e-12 (p); the host reads it to 2e-12."""
    err = _les()
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("arm,field", [("rho", "k"), ("alphat", "e"), ("K", "e")])
def test_les_with_a_wrong_term_fails_the_bar(arm, field):
    err = _les(arm)
    assert err[field] > 100 * NACA_BAR, err


def test_les_with_econst_and_lust_on_e_matches_openfoam(tmp_path):
    """The same two steps with the tutorial's thermo eConst (Cv 712) and its div(phi,e) Gauss LUST grad(e). e is
    Cv (T - Tref) here, 160 times smaller than with hConst's level, so its relative reading is 2.9e-11."""
    err = _les(shipped=("eConst", "LUST"), tmp=tmp_path)
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("shipped", [("eConst",), ("LUST",)])
def test_les_without_econst_or_lust_fails_the_bar(shipped, tmp_path):
    err = _les(shipped=shipped, tmp=tmp_path)
    assert err["e"] > 100 * NACA_BAR, err


SHIPPED = ("eConst", "LUST", "backward", "turbulentInlet")


def test_les_with_the_tutorials_own_dictionaries_matches_openfoam(tmp_path):
    """Three steps with ddtSchemes backward and the turbulentInlet beside eConst and LUST: every dictionary is then
    the tutorial's but the linear tolerances. The first step of a run is Euler, the second and third take the level
    before the old one of rho, U, e, k, p, K and the flux. OpenFOAM itself, started from a state that carries those
    levels as files (U_0, rho_0, ...), takes backward in the first step too: `_les_restart` below."""
    err = _les(shipped=SHIPPED, tmp=tmp_path)
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("arm,field", [("wave", "p"), ("K00", "e"), ("level", "U"), ("draw", "U")])
def test_les_backward_with_a_wrong_term_fails_the_bar(arm, field, tmp_path):
    err = _les(arm, shipped=SHIPPED, tmp=tmp_path)
    assert err[field] > 100 * NACA_BAR, err


def _les_restart(tmp, arm=None):
    """The tutorial LES/pitzDaily restarted where its own run stopped (0.002 s, time index 200): the start state
    carries U_0, rho_0, p_0, k_0 and phi_0, and OpenFOAM's backward uses them in the first step. Two steps."""
    case = tmp / "restart"
    shutil.copytree(DATA / "rhoPimpleLesRestart", case)
    (case / "constant/polyMesh").symlink_to(DATA / "rhoPimpleLes/constant/polyMesh")
    if arm == "time":
        shutil.rmtree(case / "0/uniform")
    if arm == "file":
        (case / "0/rho_0").unlink()
    s = open_case(case, backend="ell", log=lambda *a, **k: None)
    if arm == "euler":      # a first step that ignores the files, as the solver did before it refused them
        s.w00 = 0.0
    if arm == "K":          # K's old level taken from the first outer corrector, as on a start without old levels
        s._K_old = False
    if arm == "e":          # the energy before the old level taken as zero instead of the start value
        s.old[0]["e"] = 0.0 * s.old[0]["e"]
    for _ in range(2):
        s.step()
    ref = np.load(DATA / "rhoPimpleLesRestart_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "e": s.thermo.he.internal, "rho": s.rho,
           "k": s.turb.k.internal, "nut": s.turb.nut.internal}
    return {name: np.abs(v - ref[f"{name}_2"]).max() / (np.ptp(ref["p_2"]) if name == "p" else np.abs(ref[f"{name}_2"]).max())
            for name, v in got.items()}


def test_les_restart_with_old_time_files_matches_openfoam(tmp_path):
    """Measured: U 3.6e-12, p 7.9e-13, e 1.5e-11, k 1.5e-12. What OpenFOAM does there: every field with a file is
    backward at once; the energy too, with both older levels the start value (the thermo model makes them where p
    has them); K's levels are made from U's, and its old level is the start's, not the first outer corrector's."""
    err = _les_restart(tmp_path)
    assert all(v < NACA_BAR for v in err.values()), err


@pytest.mark.parametrize("arm", ["euler", "K", "e"])
def test_les_restart_with_a_wrong_old_level_fails_the_bar(arm, tmp_path):
    err = _les_restart(tmp_path, arm)
    assert err["e"] > 100 * NACA_BAR, err


@pytest.mark.parametrize("arm,what", [("time", "uniform/time"), ("file", "rho_0")])
def test_les_restart_refuses_a_state_it_cannot_take_as_openfoam_does(arm, what, tmp_path):
    with pytest.raises(NotImplementedError, match=what):
        _les_restart(tmp_path, arm)


def test_backward_holds_its_older_levels_as_device_state_but_not_from_files(tmp_path):
    s = _les("holders", shipped=SHIPPED, tmp=tmp_path)
    assert {"rho_00", "p_00", "K_00", "p_00.outlet", "rho_00.outlet"} <= {h[0] for h in s.state_holders()}
    case = tmp_path / "restart"
    shutil.copytree(DATA / "rhoPimpleLesRestart", case)
    (case / "constant/polyMesh").symlink_to(DATA / "rhoPimpleLes/constant/polyMesh")
    with pytest.raises(NotImplementedError, match="on the device"):
        open_case(case, backend="ell", log=lambda *a, **k: None).state_holders()


def test_les_with_consistent_matches_openfoam(tmp_path):
    """PIMPLE `consistent yes` (pcEqn.H, SIMPLEC's rAtU) with backward, eConst, LUST and a fixed inlet, three steps:
    e 2.5e-11, U 8.1e-13. The corrector without it is 1.2e-5 off in e."""
    shipped = ("eConst", "LUST", "backward", "consistent")
    err = _les(shipped=shipped, tmp=tmp_path)
    assert all(v < NACA_BAR for v in err.values()), err
    err = _les("simple", shipped=shipped, tmp=tmp_path / "arm")
    assert err["e"] > 100 * NACA_BAR, err


DUCT_BAR = {"U": 1e-8, "p": 1e-8, "T": 1e-8, "rho": 1e-8, "k": 1e-8, "epsilon": 1e-8, "nut": 1e-8}


def _duct(n=2, arm=None):
    """The tutorial RAS/angledDuct of rhoPimpleFoam (kEpsilon, a DarcyForchheimer zone, a mass flow rate inlet with
    turbulentIntensityKineticEnergyInlet and turbulentMixingLengthDissipationRateInlet, SIMPLErho, p and pFinal
    relaxed by a table of the time, turbOnFinalIterOnly no) with the duct shortened to 4,400 cells, eight outer
    correctors and a residualControl of (U|k|epsilon) with tolerance 0.05 and relTol 0.3, every linear solve at 1e-14
    on both sides (pc ~/flx/rho/ref/rpduct_s.sh). OpenFOAM v2412 meets the criteria in step 1 after 5 correctors and
    runs all 8 in step 2. Returns the errors after step n and the correctors each step took."""
    s = open_case(DATA / "rhoPimpleDuct", backend="ell", log=lambda *a, **k: None)
    if arm == "control":      # the residualControl ignored: every step runs its eight correctors
        s.outer_control = []
    if arm == "lag":          # the inlets' stored value moved when the matrix is built, not after the solve
        from ttfluid.solver import turbulence
        for f in (s.turb.k, s.turb.epsilon):
            for b in f.bc.values():
                if isinstance(b, turbulence._LaggedInlet):
                    u = b.update_coeffs
                    b.update_coeffs = lambda b=b, u=u: (u(), setattr(b, "value", b.ref))[0]
    if arm == "rho":          # SIMPLErho read as no: rhoEqn.H and psi p before the corrector
        s.simple_rho = False
    if arm == "relax":        # p.relax() with the factor of the time 0 for every step
        s.case.now = 0.0
        type(s.case).now = property(lambda self: 0.0, lambda self, v: None)
    if arm == "porous":       # no porous zone
        s.porous = None
    count, cp = [], s.correct_pressure
    s.correct_pressure = lambda *a, **k: (count.__setitem__(-1, count[-1] + 1), cp(*a, **k))[1]
    try:
        for _ in range(n):
            count.append(0)
            s.step()
    finally:
        if arm == "relax":
            del type(s.case).now
            type(s.case).now = None
    ref = np.load(DATA / "rhoPimpleDuct_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "epsilon": s.turb.epsilon.internal, "nut": s.turb.nut.internal}
    err = {name: np.abs(v - ref[f"{name}_{n}"]).max() / (np.ptp(ref[f"{name}_{n}"]) if name == "p" else np.abs(ref[f"{name}_{n}"]).max())
           for name, v in got.items()}
    return err, count


@pytest.mark.parametrize("n", [1, 2])
def test_duct_steps_and_outer_correctors_match_openfoam(n):
    err, count = _duct(n)
    assert count == [5, 8][:n], count
    assert all(err[k] < DUCT_BAR[k] for k in DUCT_BAR), err


def test_duct_without_its_residual_control_runs_every_corrector_and_fails_the_bar():
    err, count = _duct(1, "control")
    assert count == [8] and err["U"] > 1e3 * DUCT_BAR["U"], (count, err)


@pytest.mark.parametrize("arm,field", [("lag", "k"), ("rho", "rho"), ("relax", "p"), ("porous", "U")])
def test_duct_with_a_wrong_term_fails_the_bar(arm, field):
    err, _ = _duct(1, arm)
    assert err[field] > 10 * DUCT_BAR[field], err


def test_the_device_program_refuses_what_only_the_host_solver_takes_of_the_duct():
    from ttfluid.resident import program
    s = open_case(DATA / "rhoPimpleDuct", backend="ell", log=lambda *a, **k: None)
    assert s.program_refusals() == ["SIMPLErho yes", "turbOnFinalIterOnly no", "a porosity model", "field relaxation of p"]
    with pytest.raises(NotImplementedError, match="residualControl"):
        program.build(s)
    s = open_case(DATA / "rhoPimpleDuct", backend="ell", log=lambda *a, **k: None)
    s.outer_control = []
    with pytest.raises(NotImplementedError, match="SIMPLErho yes, turbOnFinalIterOnly no"):
        program.build(s)


def _adj_cavity(tmp_path):
    case = tmp_path / "rhoPimpleCavityAdj"
    shutil.copytree(DATA / "rhoPimpleCavity", case)
    cd = case / "system" / "controlDict"
    cd.write_text(cd.read_text() + "\nadjustTimeStep  yes;\nmaxCo           0.5;\n")
    return case


@pytest.mark.parametrize("arm", [False, True])
def test_adjustable_time_step_against_openfoam(tmp_path, arm):
    """rhoPimpleFoam with adjustTimeStep yes, maxCo 0.5: five steps of RAS/cavity against OpenFOAM v2412 fp64
    (compressibleCourantNo.H + setInitialDeltaT.H + setDeltaT.H). Step 1 cuts deltaT from 0.01 to 0.009318 s.
    With adjustTimeStep disabled (fixed step), deltaT and U fail the bar."""
    case = _adj_cavity(tmp_path)
    s = open_case(case, backend="ell", log=lambda *a, **k: None)
    if arm:
        s.adjust = False
    dts = []
    for _ in range(5):
        s.step()
        dts.append(float(s.deltaT))
    ref = np.load(DATA / "rhoPimpleCavity_adj_v2412.npz")
    dt_err = float(np.abs(np.array(dts) - ref["deltaT"]).max() / ref["deltaT"].min())
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "T": s.thermo.T.internal,
           "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal}
    err = {k: float(np.abs(v - ref[k]).max() / max(float(np.abs(ref[k]).max()), 1e-30)) for k, v in got.items()}
    if arm:
        assert dt_err > 5e-2 and err["U"] > 5e-3, (dt_err, err)
    else:
        assert dt_err < 1e-8 and max(err.values()) < 1e-7, (dt_err, err)


@pytest.mark.parametrize("arm", [False, True])
def test_adjustable_time_step_device_program_on_the_emulator(tmp_path, arm):
    """rhoPimpleFoam adjustTimeStep yes in the traced device program (fp32 on the emulator), five steps of
    RAS/cavity against OpenFOAM v2412 fp64. With adjustTimeStep disabled (fixed step), deltaT and U fail."""
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import apply_state, build
    case = _adj_cavity(tmp_path)
    s = open_case(case, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
    if arm:
        s.adjust = False
    me = MachineEmu(Machine(build(s, 5), s.mesh, 4, log=lambda *a, **k: None))
    hist = me.run()
    s2 = open_case(case, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
    apply_state(s2, me.state(), 5)
    ref = np.load(DATA / "rhoPimpleCavity_adj_v2412.npz")
    dts = np.array([float(r.get("deltaT", s.deltaT)) for r in hist])
    dt_err = float(np.abs(dts - ref["deltaT"]).max() / ref["deltaT"].min())
    got = {"U": s2.U.internal, "p": s2.p.internal + s2.p_offset, "T": s2.thermo.T.internal,
           "k": s2.turb.k.internal, "omega": s2.turb.omega.internal, "nut": s2.turb.nut.internal}
    err = {k: float(np.abs(v - ref[k]).max() / max(float(np.abs(ref[k]).max()), 1e-30)) for k, v in got.items()}
    if arm:
        assert dt_err > 5e-2 and err["U"] > 5e-3, (dt_err, err)
    else:
        assert dt_err < 1e-4 and max(err.values()) < 1e-4, (dt_err, err)

"""buoyantPimpleFoam against OpenFOAM v2412: the tutorial heatTransfer/buoyantPimpleFoam/hotRoom (kEpsilon, heRhoThermo,
energy in h, a closed room pinned in pRefCell, a ceiling with a heat capacity, a floor patch heated by setFields), two
time steps with both sides at 1e-14 linear tolerances. `start` is the tutorial's own start (tests/data/hotRoom), `t200`
OpenFOAM's state at 200 s as 0/ (hotRoom_t200.tgz), where the room moves. OpenFOAM against itself with another p_rgh
preconditioner differs after two steps by U 3.8e-9, h 1.1e-10, p_rgh 2.6e-9 from the start and U 2.9e-7, h 3.5e-9,
p_rgh 8.0e-8 from 200 s, so the bars are about ten times that. h and rho of the first step are solved before the
pressure and read OpenFOAM to round-off. Broken arms show the gate can fail."""
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_pimple, rho_simple
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
BAR = {"start": {"U": 5e-8, "k": 5e-8, "epsilon": 5e-8, "p_rgh": 5e-8, "dpdt": 5e-8, "h": 2e-9, "rho": 1e-10},
       "t200": {"U": 3e-6, "k": 5e-7, "epsilon": 5e-7, "p_rgh": 5e-7, "dpdt": 5e-7, "h": 5e-8, "rho": 1e-9}}
ONE = 1e-11      # h and rho after one step


def _steps(tmp_path, state, arm=None):
    """({field: error after one step}, {field: error after two}), each max |ours - OpenFOAM| over max |OpenFOAM|
    (p_rgh and dpdt over OpenFOAM's range); Tceiling in K."""
    case = DATA / "hotRoom"
    if state == "t200":
        case = tmp_path / "hotRoom"
        shutil.copytree(DATA / "hotRoom", case)
        shutil.rmtree(case / "0")
        with tarfile.open(DATA / "hotRoom_t200.tgz") as t:
            t.extractall(case / "0", filter="data")
    s = open_case(case, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_pimple.BuoyantPimpleFoam)
    cls, undo = type(s), []

    def patch(owner, name, value):
        undo.append((owner, name, owner.__dict__.get(name)))
        setattr(owner, name, value)
    if arm == "dpdt":          # the enthalpy equation without the pressure's time derivative
        patch(cls, "dpdt", property(lambda self: 0.0, lambda self, v: None))
    if arm == "buoyancy":      # no g h snGrad(rho) on the faces: the flux phig and the predictor's source
        s.ghf = 0 * s.ghf
    if arm == "K":             # the kinetic energy's time derivative against the K of the state the run started from
        s.steps = 1.0
    if arm == "psi":           # the pressure equation without psi ddt(p_rgh)
        s._p_ddt = lambda pEqn: None
    if arm == "work":          # the enthalpy equation without rho U.g
        s.g = 0 * s.g
    if arm == "ceiling":       # the ceiling held at its start temperature
        s.thermo.T.bc["ceiling"].advance = lambda kappa, deltaT: None
    if arm == "alphat":        # alphat with the density the continuity equation has moved, not the model's stored one
        patch(rho_pimple.RhoPimpleFoam, "alphat", rho_simple.RhoSimpleFoam.alphat)
    ref, errs = np.load(DATA / "hotRoom_v2412.npz"), []
    try:
        for n in (1, 2):
            s.step()
            got = {"U": s.U.internal, "h": s.thermo.he.internal, "rho": s.rho, "p_rgh": s.p.internal,
                   "k": s.turb.k.internal, "epsilon": s.turb.epsilon.internal, "dpdt": s.dpdt}
            err = {}
            for name, v in got.items():
                key = f"{state}_{name}_{n}"
                if key in ref:
                    r = ref[key]
                    err[name] = np.abs(v - r).max() / (np.ptp(r) if name in ("p_rgh", "dpdt") else np.abs(r).max())
            err["Tceiling"] = abs(s.thermo.T.bc["ceiling"].value.mean() - float(ref[f"{state}_Tceiling_{n}"]))
            errs.append(err)
    finally:
        for owner, name, old in undo:
            delattr(owner, name) if old is None else setattr(owner, name, old)
    return errs


@pytest.mark.parametrize("state", ["start", "t200"])
def test_time_steps_match_openfoam(tmp_path, state):
    one, two = _steps(tmp_path, state)
    assert one["h"] < ONE and one["rho"] < ONE and one["Tceiling"] < 1e-10, one
    assert all(two[k] < v for k, v in BAR[state].items()) and two["Tceiling"] < 1e-10, two


@pytest.mark.parametrize("arm,field", [("dpdt", "h"), ("buoyancy", "U"), ("psi", "p_rgh"), ("work", "h")])
def test_a_wrong_equation_fails_the_bar(tmp_path, arm, field):
    _, two = _steps(tmp_path, "t200", arm)
    assert two[field] > 10 * BAR["t200"][field], two


@pytest.mark.parametrize("arm", ["K", "ceiling", "alphat"])
def test_a_wrong_enthalpy_equation_fails_the_first_step(tmp_path, arm):
    """The room moves at 0.16 m/s and the ceiling warms 3e-5 K a step, so these are small terms: after two steps they
    read 6.4e-8, 8.3e-8 and 2.8e-7 in h, one to six times the two-step bar. The first step's h, which reads OpenFOAM
    to 5.5e-14, is the gate that sees them: 6.9e-8, 2.9e-8 and 1.9e-7."""
    one, two = _steps(tmp_path, "t200", arm)
    assert one["h"] > 1000 * ONE, one
    if arm == "ceiling":
        assert two["Tceiling"] > 1e-6, two


def test_k_epsilon_floors_stay_under_a_slow_flow_in_single_precision(tmp_path):
    """RASModel's kMin and epsilonMin are 1e-15 in both precisions. hotRoom's epsilon falls below 1e-6 soon after
    200 s; floors of 1e-6 (the single-precision SMALL) hold it there, which by 600 s has taken k to its floor in every
    cell and the heat through the ceiling to a third of OpenFOAM's. 60 steps from OpenFOAM's 200 s state."""
    def smallest(entries=""):
        case = tmp_path / ("hotRoom" + entries[:4].strip())
        shutil.rmtree(case, ignore_errors=True)
        shutil.copytree(DATA / "hotRoom", case)
        shutil.rmtree(case / "0")
        with tarfile.open(DATA / "hotRoom_t200.tgz") as t:
            t.extractall(case / "0", filter="data")
        f = case / "constant" / "turbulenceProperties"
        text = f.read_text()
        assert "printCoeffs" in text
        f.write_text(text.replace("printCoeffs", entries + "\n    printCoeffs", 1))
        s = open_case(case, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
        for _ in range(60):
            s.step()
        return s.turb.kMin, s.turb.epsilonMin, float(s.turb.epsilon.internal.min())
    kMin, epsilonMin, low = smallest()
    assert (kMin, epsilonMin) == (1e-15, 1e-15) and 1e-7 < low < 9e-7, (kMin, epsilonMin, low)
    assert smallest("kMin 1e-6; epsilonMin epsilonMin [0 2 -3 0 0] 1e-6;") == (1e-6, 1e-6, np.float32(1e-6))


def test_backward_is_refused(tmp_path):
    """rhoPimpleFoam takes ddtSchemes backward; with p_rgh and the lumped-mass wall it has no grade, so it is refused."""
    case = tmp_path / "hotRoom"
    shutil.copytree(DATA / "hotRoom", case)
    f = case / "system" / "fvSchemes"
    text = f.read_text()
    assert "Euler" in text
    f.write_text(text.replace("Euler", "backward"))
    with pytest.raises(NotImplementedError, match="ddtSchemes default backward .*Euler for buoyantPimpleFoam"):
        open_case(case, backend="ell", log=lambda *a, **k: None)


def test_consistent_is_refused(tmp_path):
    """rhoPimpleFoam takes PIMPLE consistent yes; the p_rgh corrector has no grade with it, so it is refused."""
    case = tmp_path / "hotRoom"
    shutil.copytree(DATA / "hotRoom", case)
    f = case / "system" / "fvSolution"
    text = f.read_text()
    assert "nOuterCorrectors" in text
    f.write_text(text.replace("nOuterCorrectors", "consistent yes;\n    nOuterCorrectors", 1))
    with pytest.raises(NotImplementedError, match="consistent"):
        open_case(case, backend="ell", log=lambda *a, **k: None)


@pytest.mark.parametrize("arm", [None, "gradient", "rise"])
def test_the_program_state_is_all_a_step_needs(arm):
    """A device program carries the fields, the flux and `state_holders` across a time step and nothing else. A
    solver opened fresh and given only those after two steps of hotRoom takes the third step exactly as the
    solver that ran on. Without the gradient the last corrector left on p_rgh's walls (the arm) the momentum
    predictor differs and U is 5.1e-2 off; without the ceiling's rise its temperature loses the 1.3e-4 K it had."""
    opened = lambda: open_case(DATA / "hotRoom", backend="ell", log=lambda *a, **k: None)
    a, b = opened(), opened()
    a.step(), a.step()
    for fa, fb in zip(a.fields(), b.fields()):
        fb.internal = fa.internal.copy()
        for k, patch in fa.bc.items():
            fb.bc[k].value = patch.value.copy()
    b.phi, b.time = a.phi.copy(), a.time
    for (name, get, _, _), (_, _, put, _) in zip(a.state_holders(), b.state_holders()):
        if arm is None or not name.endswith(arm):
            put(np.array(get(), copy=True))
    a.step(), b.step()
    off = float(np.abs(b.U.internal - a.U.internal).max() / np.abs(a.U.internal).max())
    Tc = [float(np.mean(s.thermo.T.bc["ceiling"].value)) for s in (a, b)]
    if arm == "gradient":
        assert off > 1e-3, off
    elif arm == "rise":
        assert Tc[0] - Tc[1] > 1e-4, Tc      # the rise of the first two steps
    else:
        assert off == 0 and Tc[0] == Tc[1], (off, Tc)


def test_a_heavy_wall_warms_in_single_precision():
    """The lumped-mass ceiling moves 1e-5 K a step late in hotRoom, under the 3e-5 K single precision resolves at
    300 K. Its rise is summed on its own: a thousand such steps in float32 give 1e-2 K to 1e-4 of it. Summed into
    the temperature (the arm) they give nothing."""
    s = open_case(DATA / "hotRoom", backend="ell", log=lambda *a, **k: None)
    b = s.thermo.T.bc["ceiling"]
    f32 = np.float32
    b.snGrad = lambda: np.full(b.value.shape, -1e-5 * b.capacity / b.patch.magSf.sum(), f32)
    T = b.value.astype(f32)
    for _ in range(1000):
        b.advance(f32(1.0), f32(1.0))
        b.rise, b.value = b.rise.astype(f32), b.value.astype(f32)
        T = (T + f32(1e-5)).astype(f32)
    assert abs(float(b.rise.mean()) / 1e-2 - 1) < 1e-4, b.rise.mean()
    assert abs(float(b.value.mean()) - 300.01) < 2e-5, b.value.mean()
    assert float(T.mean()) == 300.0

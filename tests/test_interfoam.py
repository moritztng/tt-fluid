"""interFoam against OpenFOAM v2412 on the damBreak tutorial, every linear solve to 1e-14: single time steps from
rest and from OpenFOAM's own state at t = 0.2 s, and the arms that must fail."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver.inter import InterFoam

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
BAR = 1e-9


def maxrel(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "damBreak_v2412.npz")


def _case(tmp_path, deltaT, state=None):
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    s = re.sub(r"adjustTimeStep\s+yes", "adjustTimeStep no", ctl.read_text())
    ctl.write_text(re.sub(r"deltaT\s+\S+;", f"deltaT {deltaT};", s, count=1))
    for f in (state.iterdir() if state else ()):
        shutil.copy(f, case / "0" / f.name)
    return case


def _errors(s, ref, times):
    for t in times:
        s.step()
        yield {"alpha": maxrel(s.alpha.internal, ref[f"{t}/alpha.water"]), "U": maxrel(s.U.internal, ref[f"{t}/U"]),
               "p_rgh": maxrel(s.p_rgh.internal, ref[f"{t}/p_rgh"]), "phi": maxrel(s.phi.i, ref[f"{t}/phi"])}


def test_steps_from_rest(tmp_path, ref):
    s = InterFoam(_case(tmp_path, 0.001), log=lambda *a: None)
    for e in _errors(s, ref, ("0.001", "0.002", "0.003")):
        assert max(e.values()) < BAR, e


def test_steps_from_openfoam_state(tmp_path, ref):
    """From t = 0.2 s the front is moving along the floor: the limiter, the compression flux, surface tension and the
    open top are all active."""
    s = InterFoam(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), log=lambda *a: None)
    for e in _errors(s, ref, ("0.2005", "0.201", "0.2015")):
        assert max(e.values()) < BAR, e
        assert -1e-6 <= s.alpha.internal.min() and s.alpha.internal.max() <= 1 + 1e-6


@pytest.mark.parametrize("arm", ["compress", "limit", "sigma", "top"])
def test_arms_fail(tmp_path, ref, arm, monkeypatch):
    """Without the compression flux, without the limiter, without surface tension, and with the open top's velocity
    condition not counted as value-fixing, the same step is off by orders more than the bar."""
    if arm == "top":
        from ttfluid.solver.fields import PressureInletOutletVelocity
        monkeypatch.setattr(PressureInletOutletVelocity, "fixes_value", False)
    s = InterFoam(_case(tmp_path, 0.0005, DATA / "damBreak_t0.2"), log=lambda *a: None)
    if arm == "sigma":
        s.sigma = 0.0
    elif arm != "top":
        setattr(s, arm, False)
    e = next(_errors(s, ref, ("0.2005",)))
    assert max(e.values()) > 1e3 * BAR, e
    if arm == "limit":      # the unlimited flux leaves [0, 1] in one step
        assert s.alpha.internal.min() < -1e-6 or s.alpha.internal.max() > 1 + 1e-6


def test_adjustable_run_to_openfoam_state(tmp_path):
    """The tutorial's own time stepping (maxCo 1, maxAlphaCo 1, steps fitted to the write time) from rest to
    t = 0.2 s lands on OpenFOAM's state: the front has reached the obstacle."""
    from ttfluid.solver.foamio import read_field
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    ctl.write_text(re.sub(r"writeInterval\s+\S+;", "writeInterval 0.2;", ctl.read_text()))
    s = InterFoam(case, log=lambda *a: None)
    s.run(end=0.2)
    assert s.time == 78 and abs(s.t - 0.2) < 1e-12
    for f in (s.alpha, s.U, s.p_rgh):
        want = np.asarray(read_field(DATA / "damBreak_t0.2" / f.name)["internal"], float)
        assert maxrel(f.internal, want) < 1e-7, f.name

"""icoFoam (PISO; Euler and backward) against OpenFOAM v2412 on the cavity tutorial: single steps with every linear
solve to 1e-14, and the stock tutorial run to its end time."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver.pimple import PimpleFoam

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
QUIET = dict(log=lambda *a, **k: None)


def maxrel(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "cavity_v2412.npz")


@pytest.fixture
def cavity(tmp_path):
    case = tmp_path / "cavity"
    shutil.copytree(ROOT / "cases" / "cavity", case)
    shutil.copy(DATA / "fvSolution.cavity.tight", case / "system" / "fvSolution")
    return case


@pytest.fixture
def cavity_t01(cavity):
    """The cavity restarted from OpenFOAM's own fields and flux at t = 0.1."""
    for f in (DATA / "cavity_t0.1").iterdir():
        shutil.copy(f, cavity / "0" / f.name)
    return cavity


def _steps(s, ref, times):
    for t in times:
        s.step()
        yield max(maxrel(s.U.internal, ref[f"{t}/U"]), maxrel(s.p.internal, ref[f"{t}/p"]))


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_from_rest(cavity, ref, backend):
    assert max(_steps(PimpleFoam(cavity, backend=backend, **QUIET), ref, ("0.005", "0.01", "0.015"))) < 1e-9


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_from_openfoam_state(cavity_t01, ref, backend):
    assert max(_steps(PimpleFoam(cavity_t01, backend=backend, **QUIET), ref, ("0.105", "0.11"))) < 1e-9


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_icofoam_backward(cavity, backend):
    """backward: the first step is Euler, then two old levels of U and of the flux."""
    f = cavity / "system" / "fvSchemes"
    f.write_text(f.read_text().replace("Euler", "backward"))
    ref = np.load(DATA / "cavity_backward_v2412.npz")
    s = PimpleFoam(cavity, backend=backend, **QUIET)
    assert max(_steps(s, ref, ("0.005", "0.01", "0.015", "0.02", "0.025"))) < 1e-9


@pytest.mark.parametrize("dtype,bar", [(np.float64, 2e-6), (np.float32, 5e-6)])
def test_icofoam_cavity_end_time(dtype, bar):
    """The stock tutorial (PCG and smoothSolver tolerances as shipped) at t = 0.5 against OpenFOAM's own stock run.
    The two sides stop their linear solves at different iterates, so the bar is the solver tolerance, not round-off."""
    ref = np.load(DATA / "cavity_t0.5_v2412.npz")
    s = PimpleFoam(ROOT / "cases" / "cavity", backend="ell", dtype=dtype, **QUIET)
    for _ in range(100):
        s.step()
    assert abs(s.t - 0.5) < 1e-12
    assert maxrel(np.asarray(s.U.internal, float), ref["U"]) < bar
    assert maxrel(np.asarray(s.p.internal, float), ref["p"]) < bar


@pytest.mark.parametrize("drop", ["ddt", "ddt_corr"])
def test_a_dropped_old_time_term_fails(cavity_t01, ref, drop):
    """The gate can fail: without the old-time velocity in the momentum equation, or without the old-time flux in
    the pressure equation (ddtCorr), a step leaves OpenFOAM's by far more than the bar."""
    s = PimpleFoam(cavity_t01, backend="ell", **QUIET)
    if drop == "ddt":
        ddt = s.ops.ddt
        s.ops.ddt = lambda field, rDeltaT, old, c=1.0: ddt(field, rDeltaT, 0.0 * old, c)
    else:
        s.ops.ddt_coupling = lambda phiCorr, phi, U: 0.0 * phi
    assert max(_steps(s, ref, ("0.105",))) > 1e-4

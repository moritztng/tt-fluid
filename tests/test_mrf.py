"""MRFProperties and the pressure reference cell against OpenFOAM v2412: the rotatingCylinders tutorial as shipped
(laminar, the whole mesh one MRF zone at 100 rad/s, the outer wall in nonRotatingPatches, no fixed pressure anywhere so
p is pinned in pRefCell), every solve to 1e-13, iterations 1-3 (tests/data/rotatingCylinders_v2412.npz).

The first iteration's pressure is zero up to the solver tolerance (an axisymmetric predictor has no divergence), so
each field's error is measured against that field's largest value over the three iterations."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import mrf
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "rotatingCylinders_v2412.npz")


@pytest.fixture
def case(tmp_path):
    c = tmp_path / "rotatingCylinders"
    shutil.copytree(DATA / "rotatingCylinders", c)
    return c


def worst(case, ref, backend="ell"):
    s = SimpleFoam(case, turbulence=False, backend=backend, log=lambda *a, **k: None)
    scale = {n: max(np.abs(ref[f"simple/{it}/{n}"]).max() for it in (1, 2, 3)) for n in ("U", "p")}
    err = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            err = max(err, np.abs(x - ref[f"simple/{it}/{name}"]).max() / scale[name])
    return err


@pytest.mark.parametrize("backend", ["ell", "face"])
def test_rotating_cylinders(case, ref, backend):
    assert worst(case, ref, backend) < 1e-9


def test_zone_faces(case):
    """The inner wall turns with the frame, the outer wall is held still, and the frame's own flux closes per cell."""
    from ttfluid.solver.mesh import Mesh
    m = Mesh(case)
    r = mrf.MRF(case, m)
    assert set(r.wall) == {"innerWall"} and r.keep_b["outerWall"].all() and not r.keep_b["innerWall"].any()
    moving, vel = r.wall["innerWall"]
    radius = np.hypot(*m.patch["innerWall"].Cf[:, :2].T)
    assert moving.all() and np.allclose(np.hypot(*vel[:, :2].T), 100.0 * radius, rtol=1e-12)
    net = np.zeros(m.nCells)
    np.add.at(net, m.owner[:m.nInternalFaces], r.flux_i)
    np.add.at(net, m.neighbour, -r.flux_i)
    assert np.abs(net).max() < 1e-6 * np.abs(r.flux_i).max()


def _no_coriolis(monkeypatch):
    init = mrf.MRF.__init__
    monkeypatch.setattr(mrf.MRF, "__init__", lambda self, *a: (init(self, *a), self.omega.fill(0.0))[0])


def _absolute_flux(monkeypatch):
    init = mrf.MRF.__init__
    monkeypatch.setattr(mrf.MRF, "__init__", lambda self, *a: (init(self, *a), self.flux_i.fill(0.0))[0])


def _wall_at_rest(monkeypatch):
    monkeypatch.setattr(mrf.MRF, "correct_boundary_velocity", lambda self, U: None)


def _other_reference_cell(monkeypatch):
    from ttfluid.solver.simple import Case
    init = Case.__init__
    monkeypatch.setattr(Case, "__init__", lambda self, *a: (init(self, *a),
                                                            self.solution["SIMPLE"].update(pRefCell=["3000"]))[0])


@pytest.mark.parametrize("breakage", [_no_coriolis, _absolute_flux, _wall_at_rest, _other_reference_cell])
def test_broken_mrf_fails(case, ref, breakage, monkeypatch):
    """The gate can fail: each piece of the zone left out, or the pressure pinned in another cell."""
    breakage(monkeypatch)
    assert worst(case, ref) > 1e-6


def test_no_reference_refuses(case):
    f = case / "system/fvSolution"
    f.write_text(f.read_text().replace("pRefCell", "//pRefCell"))
    with pytest.raises(NotImplementedError, match="pRefCell"):
        SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)


@pytest.fixture
def sst(case):
    """The same mesh and zone with k-omega SST (wall functions on both walls), started from OpenFOAM's own state after
    its first iteration; k and omega solved by 2000 sweeps, since omega spans five decades and a residual tolerance
    leaves the interior's eddy viscosity 1e-6 loose in either code."""
    shutil.copytree(DATA / "rotatingCylindersSST", case, dirs_exist_ok=True)
    return case


def worst_sst(case):
    ref = np.load(DATA / "rotatingCylindersSST_v2412.npz")
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    err = 0.0
    for it in (2, 3):
        s.iterate()
        for name, f in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            err = max(err, np.abs(f.internal - r).max() / np.abs(r).max())
    return err


def test_rotating_cylinders_sst(sst):
    assert worst_sst(sst) < 1e-9


@pytest.mark.parametrize("breakage", [_no_coriolis, _absolute_flux, _wall_at_rest])
def test_broken_mrf_fails_sst(sst, breakage, monkeypatch):
    breakage(monkeypatch)
    assert worst_sst(sst) > 1e-6

"""fvOptions explicitPorositySource against OpenFOAM v2412 on the simpleCar tutorial's mesh and porous zone (laminar,
the airIntake ramp removed, every solve to 1e-13, iterations 1-3; tests/data/simpleCarPorous_v2412.npz):

  shipped  DarcyForchheimer with the tutorial's d (5e7 -1000 -1000), f 0
  rotF     DarcyForchheimer d (5e5 -1000 -1000), f (30 -0.5 -0.5), coordinateSystem turned 30 degrees about z
  fixed    fixedCoeff alpha (500 -1000 -1000), beta (20 -0.5 -0.5) in the turned system"""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields, porosity
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "simpleCarPorous_v2412.npz")


def make(tmp_path, variant):
    c = tmp_path / "simpleCarPorous"
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / f"system/fvOptions.{variant}", c / "system/fvOptions")
    return c


def worst(case, ref, variant, its=(1, 2, 3)):
    s = SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)
    err = 0.0
    for it in its:
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{variant}/{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
    return err


@pytest.mark.parametrize("variant", ["shipped", "rotF", "fixed"])
def test_porous_zone(tmp_path, ref, variant):
    assert worst(make(tmp_path, variant), ref, variant) < 1e-9


def test_tensors(tmp_path):
    """Negative entries scale the largest one, f is halved, and the tensor is turned into the zone's axes."""
    from ttfluid.solver.mesh import Mesh
    case = make(tmp_path, "rotF")
    m = Mesh(case)
    r = porosity.Porosity(case, m, 2.0)
    cells = np.flatnonzero(r.diag0)
    assert len(cells) == 10 and not r.off1[np.setdiff1d(np.arange(m.nCells), cells)].any()
    V = m.V[cells]
    assert np.allclose(r.diag0[cells] / V, 2.0 * 5e5 * (1 + 1000 + 1000), rtol=1e-12)
    assert np.allclose(r.diag1[cells] / V, 0.5 * 30 * (1 + 0.5 + 0.5), rtol=1e-12)
    e1 = np.array([0.866025, 0.5, 0.0])
    e1 /= np.sqrt(e1 @ e1)
    Cd = (r.off0[cells[0]] + np.eye(3) * r.diag0[cells[0]]) / V[0]
    assert np.allclose(Cd @ e1, 2.0 * 5e5 * e1, rtol=1e-10)


def _no_rotation(monkeypatch):
    monkeypatch.setattr(porosity, "_rotation", lambda cs: np.eye(3))


def _f_not_halved(monkeypatch):
    init = porosity.Porosity.__init__

    def twice(self, *a):
        init(self, *a)
        self.diag1 *= 2.0
        self.off1 *= 2.0
    monkeypatch.setattr(porosity.Porosity, "__init__", twice)


def _negative_as_given(monkeypatch):
    monkeypatch.setattr(porosity, "_resistance", lambda v: np.abs(porosity._vec(v)))


def _isotropic_split(monkeypatch):
    """The whole of Cd in the source and none in the diagonal: the same converged flow, another iteration path."""
    init = porosity.Porosity.__init__

    def explicit(self, *a):
        init(self, *a)
        for d, o in ((self.diag0, self.off0), (self.diag1, self.off1)):
            o += np.eye(3) * d[:, None, None]
            d[:] = 0.0
    monkeypatch.setattr(porosity.Porosity, "__init__", explicit)


def _no_zone(monkeypatch):
    monkeypatch.setattr(porosity, "sources", lambda path: [])


@pytest.mark.parametrize("arm, variant", [(_no_rotation, "rotF"), (_f_not_halved, "rotF"), (_negative_as_given, "shipped"),
                                          (_isotropic_split, "fixed"), (_no_zone, "shipped")])
def test_broken_arms_fail(tmp_path, ref, monkeypatch, arm, variant):
    arm(monkeypatch)
    assert worst(make(tmp_path, variant), ref, variant, its=(1,)) > 1e-6


def ke_worst(tmp_path):
    """The turned zone under k-epsilon with wall functions (the tutorial's own model), OpenFOAM's iteration 2."""
    case = make(tmp_path, "rotF")
    for f in ("0/k", "0/epsilon", "0/nut", "constant/turbulenceProperties"):
        shutil.copy(case / f"{f}.kEpsilon", case / f)
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    s.iterate()
    s.iterate()
    r = np.load(DATA / "simpleCarPorousKE_v2412.npz")
    fields = {"U": s.U, "p": s.p, **{n: getattr(s.turb, n) for n in ("k", "epsilon", "nut")}}
    return max(np.abs(f.internal - r[f"2/{n}"]).max() / np.abs(r[f"2/{n}"]).max() for n, f in fields.items())


def test_porous_zone_k_epsilon(tmp_path):
    assert ke_worst(tmp_path) < 1e-9


def test_k_epsilon_without_the_zone_fails(tmp_path, monkeypatch):
    _no_zone(monkeypatch)
    assert ke_worst(tmp_path) > 1e-3


UNIFORM = ("type            surfaceNormalFixedValue;\n        refValue        uniform 1.2;",
           "type uniformNormalFixedValue; uniformValue constant 1.2;")


def test_uniform_normal_inlet(tmp_path, ref):
    """The air intake as uniformNormalFixedValue: OpenFOAM's fields are the surfaceNormalFixedValue ones bit for bit
    (~/flx/bc/ref/carPorU against carPor), so the shipped reference serves."""
    case = make(tmp_path, "shipped")
    f = case / "0/U"
    assert UNIFORM[0] in f.read_text()
    f.write_text(f.read_text().replace(*UNIFORM))
    assert worst(case, ref, "shipped") < 1e-9


def test_uniform_normal_inlet_along_x_fails(tmp_path, ref, monkeypatch):
    """The value along a fixed axis instead of the face normal."""
    init = fields.NormalFixedValue.__init__

    def along_x(self, field, patch, entry):
        init(self, field, patch, entry)
        self.value = np.abs(self.value).sum(axis=1, keepdims=True) * np.array([1.0, 0, 0])
    monkeypatch.setattr(fields.NormalFixedValue, "__init__", along_x)
    case = make(tmp_path, "shipped")
    f = case / "0/U"
    f.write_text(f.read_text().replace(*UNIFORM))
    assert worst(case, ref, "shipped", its=(1,)) > 1e-3


def test_unknown_source_is_refused(tmp_path):
    case = make(tmp_path, "shipped")
    f = case / "system/fvOptions"
    f.write_text(f.read_text().replace("explicitPorositySource", "actuationDiskSource"))
    with pytest.raises(NotImplementedError, match="actuationDiskSource"):
        SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)


def test_ramped_inlet_is_refused(tmp_path):
    case = make(tmp_path, "shipped")
    f = case / "0/U"
    f.write_text(f.read_text().replace("refValue        uniform 1.2;", "refValue uniform 1.2; ramp table ((0 0) (10 1));"))
    with pytest.raises(NotImplementedError, match="ramp"):
        SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)

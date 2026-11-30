"""Cyclic patches against OpenFOAM v2412: the pipeCyclic tutorial's 90 degree sector with its two sides as a rotational
cyclic pair (the tutorial couples them by cyclicAMI), the swirl inlet as a fixedValue list, laminar, linearUpwind,
every solve to 1e-13. SIMPLE with p relaxed by 0.3 and SIMPLEC, iterations 1-3 (tests/data/pipeCyclic_v2412.npz)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import mesh
from ttfluid.solver.simple import Case, SimpleFoam

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "pipeCyclic_v2412.npz")


@pytest.fixture
def pipe(tmp_path):
    case = tmp_path / "pipeCyclic"
    shutil.copytree(DATA / "pipeCyclic", case)
    return case


def worst(case, ref, tag):
    s = SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)
    err = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{tag}/{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
    return err


def test_pair_geometry(pipe):
    """The two halves see one face: areas, corrections and centre distances mirror through the rotation."""
    c = mesh.Mesh(pipe).cyclic[0]
    assert np.allclose(c.R @ c.R.T, np.eye(3), atol=1e-14) and abs(c.R[1, 2]) > 0.99      # a quarter turn about x
    for own, nei in ((c.SfO, c.SfN), (c.corrO, c.corrN), (c.deltaO, c.deltaN)):
        assert np.abs(nei - own @ c.R).max() < 1e-14


@pytest.mark.parametrize("tag", ["simple", "simplec"])
def test_rotational_cyclic(pipe, ref, tag):
    if tag == "simplec":
        shutil.copy(pipe / "system/fvSolution.simplec", pipe / "system/fvSolution")
    assert worst(pipe, ref, tag) < 1e-9


@pytest.mark.parametrize("wrong", [lambda R: np.eye(3), lambda R: R.T])
def test_wrong_transform_fails(pipe, ref, wrong, monkeypatch):
    """The gate can fail: the pair matched without its rotation, or with the rotation the wrong way round."""
    right = mesh.cyclic_rotation
    monkeypatch.setattr(mesh, "cyclic_rotation", lambda *a: wrong(right(*a)))
    try:
        assert worst(pipe, ref, "simple") > 1e-3
    except NotImplementedError as e:        # the wrong swirl drives inflow through the outlet
        assert "inflow" in str(e)


def test_unrelaxed_pressure_fails(pipe, ref, monkeypatch):
    relax = Case.relax
    monkeypatch.setattr(Case, "relax", lambda self, n, kind="equations": 0.0 if kind == "fields" else relax(self, n, kind))
    assert worst(pipe, ref, "simple") > 1e-3


def test_face_backend_refuses(pipe):
    with pytest.raises(NotImplementedError, match="cyclic"):
        SimpleFoam(pipe, turbulence=False, backend="face", log=lambda *a, **k: None)


def test_cyclic_ami_refuses(pipe):
    f = pipe / "constant/polyMesh/boundary"
    f.write_text(f.read_text().replace("cyclic;", "cyclicAMI;"))
    with pytest.raises(NotImplementedError, match="cyclicAMI"):
        SimpleFoam(pipe, turbulence=False, backend="ell", log=lambda *a, **k: None)


def worst_sst(case):
    """k-omega SST on the same sector, iterations 2-3 from OpenFOAM's own state after its first iteration."""
    shutil.copytree(DATA / "pipeCyclicSST", case, dirs_exist_ok=True)
    ref = np.load(DATA / "pipeCyclicSST_v2412.npz")
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    err = 0.0
    for it in (2, 3):
        s.iterate()
        for name, f in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            err = max(err, np.abs(f.internal - r).max() / np.abs(r).max())
    return err


def test_rotational_cyclic_sst(pipe):
    assert worst_sst(pipe) < 1e-8


def test_wrong_transform_fails_sst(pipe, monkeypatch):
    monkeypatch.setattr(mesh, "cyclic_rotation", lambda *a: np.eye(3))
    try:
        assert worst_sst(pipe) > 1e-3
    except NotImplementedError as e:        # without the rotation the swirl drives inflow through the outlet
        assert "inflow" in str(e)

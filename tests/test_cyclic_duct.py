"""A translational cyclic pair against OpenFOAM v2412: a sheared duct (1600 cells, 16.7 degrees non-orthogonal) whose
two sides are one cyclic pair, laminar, linearUpwind, every solve to 1e-13. SIMPLE with p relaxed by 0.3 and SIMPLEC,
iterations 1-3 (tests/data/ductCyclic_v2412.npz)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import mesh
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "ductCyclic_v2412.npz")


@pytest.fixture
def duct(tmp_path):
    case = tmp_path / "ductCyclic"
    shutil.copytree(DATA / "ductCyclic", case)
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


@pytest.mark.parametrize("tag", ["simple", "simplec"])
def test_translational_cyclic(duct, ref, tag):
    if tag == "simplec":
        shutil.copy(duct / "system/fvSolution.simplec", duct / "system/fvSolution")
    assert worst(duct, ref, tag) < 1e-9


def test_pair_is_a_translation(duct):
    c = mesh.Mesh(duct).cyclic[0]
    assert c.R is None and np.abs(c.SfO - c.SfN).max() < 1e-8 * np.abs(c.SfO).max()   # the mesh is ascii


def test_uncorrected_pair_fails(duct, ref, monkeypatch):
    """The gate can fail: the pair's faces are non-orthogonal, and without their correction the answer moves."""
    make = mesh.make_cyclic

    def flat(*a):
        c = make(*a)
        c.corrO[:], c.corrN[:] = 0.0, 0.0
        return c
    monkeypatch.setattr(mesh, "make_cyclic", flat)
    assert worst(duct, ref, "simple") > 1e-4

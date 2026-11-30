"""symmetry and symmetryPlane against OpenFOAM v2412: three laminar SIMPLE iterations on a 500-cell channel sheared
by 40 degrees with one symmetry side (tests/data/sym40, fields of the OpenFOAM run in sym40_v2412.npz)."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


def run(tmp_path, kind, backend):
    """Worst relative max-norm error of U and p over the three iterations."""
    case = tmp_path / "sym40"
    shutil.copytree(DATA / "sym40", case)
    if kind == "symmetryPlane":
        for f in (case / "constant/polyMesh/boundary", case / "0/U", case / "0/p"):
            f.write_text(re.sub(r"\bsymmetry\b", "symmetryPlane", f.read_text()))
    ref = np.load(DATA / "sym40_v2412.npz")
    s = SimpleFoam(case, turbulence=False, backend=backend, log=lambda *a, **k: None)
    worst = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{kind}/{it}/{name}"]
            worst = max(worst, np.abs(x - r).max() / np.abs(r).max())
    return worst


@pytest.mark.parametrize("kind", ["symmetry", "symmetryPlane"])
@pytest.mark.parametrize("backend", ["face", "ell"])
def test_vs_openfoam(tmp_path, kind, backend):
    assert run(tmp_path, kind, backend) < 1e-9


def test_plain_patch_gradient_fails(tmp_path, monkeypatch):
    """The arm: with grad(U) left as on a plain patch (no symmetry transform of the tensor) the same check fails."""
    monkeypatch.setattr(fields, "symmetry_grad", lambda patch, T: T)
    assert run(tmp_path, "symmetry", "ell") > 1e-6


def test_symmetry_plane_has_one_normal(tmp_path):
    case = tmp_path / "sym40"
    shutil.copytree(DATA / "sym40", case)
    for f in (case / "constant/polyMesh/boundary", case / "0/U", case / "0/p"):
        f.write_text(re.sub(r"\bsymmetry\b", "symmetryPlane", f.read_text()))
    s = SimpleFoam(case, turbulence=False, log=lambda *a, **k: None)
    p = next(p for p in s.mesh.patches if p.type == "symmetryPlane")
    n = fields.symmetry_normal(p)
    assert np.ptp(n, axis=0).max() == 0 and abs(np.linalg.norm(n[0]) - 1) < 1e-15
    assert np.allclose(n[0], p.Sf.sum(axis=0) / np.linalg.norm(p.Sf.sum(axis=0)))


def bump2d():
    """bump2D of the v2412 tutorials in its kOmegaSST setup (13,770 cells, two symmetryPlane patches, SIMPLEC, linear
    solves run out): worst relative max-norm error against OpenFOAM after three iterations from 0/."""
    s = SimpleFoam(DATA / "bump2D", backend="ell", log=lambda *a, **k: None)
    for _ in range(3):
        s.iterate()
    ref = np.load(DATA / "bump2D_v2412.npz")
    x = {"U": s.U.internal, "p": s.p.internal, **{n: getattr(s.turb, n).internal for n in s.turb.names()}}
    return max(np.abs(x[n] - ref[n]).max() / np.abs(ref[n]).max() for n in ref.files)


def test_bump2d_tutorial_vs_openfoam():
    assert bump2d() < 1e-8


def test_bump2d_without_the_transform_fails(monkeypatch):
    monkeypatch.setattr(fields, "symmetry_grad", lambda patch, T: T)
    assert bump2d() > 1e-7


def test_merged_symmetry_planes_keep_their_own_normals():
    """Mesh.merge_patches joins consecutive symmetryPlane patches with equal conditions (backwardFacingStep2D: two
    planes with opposite normals). Each member keeps its own plane; one normal for the run was 0/0 there."""
    from ttfluid.solver.mesh import Patch
    a = Patch("lower", "symmetryPlane", 0, 2, Sf=np.array([[0.0, -1.0, 0.0], [0.0, -2.0, 0.0]]))
    b = Patch("side", "symmetryPlane", 2, 1, Sf=np.array([[3.0, 0.0, 0.0]]))
    run = Patch("lower+1", "symmetryPlane", 0, 3, Sf=np.concatenate([a.Sf, b.Sf]), parts=[a, b])
    run.nf = run.Sf / np.linalg.norm(run.Sf, axis=1)[:, None]
    assert np.array_equal(fields.symmetry_normal(run), [[0, -1, 0], [0, -1, 0], [1, 0, 0]])

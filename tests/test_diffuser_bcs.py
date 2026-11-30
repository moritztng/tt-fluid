"""The six boundary conditions of the HPC conicalDiffuser case against OpenFOAM v2412, on pitzDaily: p `fixedMean` at
the outlet, k `turbulentIntensityKineticEnergyInlet` and omega `turbulentMixingLengthFrequencyInlet` at the inlet,
`kLowReWallFunction`, `nutLowReWallFunction` and `omegaWallFunction` with `blending binomial; n 2` on the lower wall
(204 of its faces above yPlusLam, 46 below, so both branches of the k wall function run). The upper wall is a symmetry
patch and the laplacians are `limited corrected 0.33`, as in the diffuser. Iterations 2 and 3 from OpenFOAM's own
iteration-1 fields (tests/data/pitzDiff_t1.tgz; OpenFOAM's iterations in pitzDiff_v2412.npz). The inlet values of k and
omega are overwritten with 1 before the solver reads them, so it has to compute them."""
import re
import tarfile

import numpy as np
import pytest

from ttfluid.solver import fields, turbulence
from ttfluid.solver.simple import SimpleFoam

from conftest import DATA

PLAIN = {"fixedMean": (fields.REGISTRY, fields.FixedValue),
         "turbulentIntensityKineticEnergyInlet": (turbulence.REGISTRY, fields.FixedValue),
         "turbulentMixingLengthFrequencyInlet": (turbulence.REGISTRY, fields.FixedValue),
         "kLowReWallFunction": (turbulence.REGISTRY, fields.ZeroGradient),
         "nutLowReWallFunction": (turbulence.REGISTRY, turbulence.NutkWallFunction)}


def prepare(case, blending="blending binomial; n 2;", start="pitzDiff_t1.tgz"):
    b = case / "constant/polyMesh/boundary"
    b.write_text(re.sub(r"(upperWall\s*\{\s*type\s+)wall;\s*inGroups\s+1\(wall\);", r"\1symmetry;", b.read_text()))
    s = case / "system/fvSchemes"
    s.write_text(s.read_text().replace("default         Gauss linear corrected;", "default Gauss linear limited corrected 0.33;")
                 .replace("default         corrected;", "default limited corrected 0.33;"))
    with tarfile.open(DATA / start) as t:
        t.extractall(case / "0", filter="data")
    for name in ("k", "omega"):
        f = case / "0" / name
        head, _, tail = f.read_text().partition("boundaryField")
        tail, n = re.subn(r"(inlet\s*\{[^}]*?value\s+)uniform [^;]+;", r"\1uniform 1;", tail, count=1)
        assert n == 1, name
        if name == "omega":
            tail, n = re.subn(r"blending\s+binomial;\s*n\s+2;", blending, tail)
            assert n == 1
        f.write_text(head + "boundaryField" + tail)


def run(case, ref="pitzDiff_v2412.npz"):
    ref = np.load(DATA / ref)
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    worst = 0.0
    for it in (2, 3):
        s.iterate()
        for name, x in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            worst = max(worst, np.abs(x.internal - r).max() / np.abs(r).max())
    return worst


def test_vs_openfoam(pitz):
    prepare(pitz)
    assert run(pitz) < 1e-8


def test_binomial2_is_binomial_n_2(pitz):
    """The diffuser's own spelling, `blending binomial2`, which v2412 does not read: the same formula."""
    prepare(pitz, blending="blending binomial2;")
    assert run(pitz) < 1e-8


@pytest.mark.parametrize("blending", ["blending stepwise;", "blending binomial; n 4;", "blending binomial;"])
def test_other_blending_is_refused(pitz, blending):
    prepare(pitz, blending=blending)
    with pytest.raises(NotImplementedError, match="omegaWallFunction on patch lowerWall: blending"):
        SimpleFoam(pitz, backend="ell", log=lambda *a, **k: None)


@pytest.mark.parametrize("name", sorted(PLAIN))
def test_plain_condition_fails(pitz, monkeypatch, name):
    """The arm, one per condition: read as the plain condition it derives from (a fixed value that is never
    recomputed, zeroGradient for k on the wall, nutkWallFunction for nut), the run is not OpenFOAM's."""
    reg, cls = PLAIN[name]
    monkeypatch.setitem(reg, name, cls)
    prepare(pitz)
    assert run(pitz) > 1e-3


def test_fixed_mean_other_than_zero_is_refused(pitz):
    prepare(pitz)
    f = pitz / "0/p"
    f.write_text(f.read_text().replace("meanValue       uniform 0;", "meanValue       uniform 2;"))
    with pytest.raises(NotImplementedError, match="fixedMean on patch outlet"):
        SimpleFoam(pitz, backend="ell", log=lambda *a, **k: None)


def relaxed(case):
    """OpenFOAM's run of the same case with `relaxationFactors { fields { p 0.3; } }`, from its own iteration 1."""
    prepare(case, start="pitzDiffRelax_t1.tgz")
    f = case / "system/fvSolution"
    text, n = re.subn(r"(relaxationFactors\s*\{)", r"\1 fields { p 0.3; }", f.read_text())
    assert n == 1
    f.write_text(text)
    return run(case, ref="pitzDiffRelax_v2412.npz")


def test_field_relaxation_with_fixed_mean_vs_openfoam(pitz):
    """p.relax() relaxes the fixedMean patch value with the cells."""
    assert relaxed(pitz) < 1e-8


def test_fixed_mean_left_out_of_the_relaxation_fails(pitz, monkeypatch):
    """The arm: the cells relaxed, the fixedMean patch value left at its new value."""
    monkeypatch.setattr(fields.FixedMean, "relax", lambda self, prev, alpha: None)
    assert relaxed(pitz) > 1e-4

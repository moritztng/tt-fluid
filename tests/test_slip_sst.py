"""k-omega SST beside a slip patch against OpenFOAM v2412: pitzDaily with its upper wall turned into a plain patch
with `slip` on every field and `limited corrected 0.33` laplacians, iterations 2 and 3 from OpenFOAM's own
iteration-1 fields (tests/data/pitzSlip_t1.tgz; OpenFOAM's iterations in pitzSlip_v2412.npz)."""
import re
import tarfile

import numpy as np

from ttfluid.solver.fields import Calculated
from ttfluid.solver.simple import SimpleFoam

from conftest import DATA


def run(case, calculated_nut=False, euler=False, steady=False):
    b = case / "constant/polyMesh/boundary"
    b.write_text(re.sub(r"(upperWall\s*\{\s*type\s+)wall;\s*inGroups\s+1\(wall\);", r"\1patch;", b.read_text()))
    s = case / "system/fvSchemes"
    s.write_text(s.read_text().replace("default         Gauss linear corrected;", "default Gauss linear limited corrected 0.33;")
                 .replace("default         corrected;", "default limited corrected 0.33;"))
    for f in ("U", "p", "k", "omega", "nut"):
        (case / "0" / f).write_text(re.sub(r"(upperWall\s*\{)[^}]*\}", r"\1 type slip; }", (case / "0" / f).read_text()))
    with tarfile.open(DATA / "pitzSlip_t1.tgz") as t:
        t.extractall(case / "0", filter="data")
    if euler:      # OpenFOAM restarted from the same fields with ddtSchemes Euler and deltaT 0.001
        f = case / "system/fvSchemes"
        f.write_text(f.read_text().replace("default         steadyState;", "default Euler;"))
        f = case / "system/controlDict"
        f.write_text(re.sub(r"deltaT\s+1;", "deltaT 0.001;", f.read_text()))
    ref = np.load(DATA / ("pitzSlipEuler_v2412.npz" if euler else "pitzSlip_v2412.npz"))
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    assert s.turb.rDeltaT == (1000.0 if euler else 0.0)
    if steady:
        s.turb.rDeltaT = 0.0
    if calculated_nut:
        s.turb.nut.bc["upperWall"].__class__ = Calculated
    worst = 0.0
    for it in (2, 3):
        s.iterate()
        for name, x in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            worst = max(worst, np.abs(x.internal - r).max() / np.abs(r).max())
    return worst


def test_vs_openfoam(pitz):
    assert run(pitz) < 1e-8


def test_formula_nut_on_the_slip_patch_fails(pitz):
    """The arm: nut on the slip patch from the SST formula at the patch (as on a calculated patch) instead of the
    cell's value is not OpenFOAM's answer from the third iteration on."""
    assert run(pitz, calculated_nut=True) > 1e-3


def test_ddt_euler_vs_openfoam(pitz):
    """`ddtSchemes default Euler` in the steady solver: k and omega carry a 1 / deltaT term, U and p none."""
    assert run(pitz, euler=True) < 1e-8


def test_ddt_euler_dropped_fails(pitz):
    """The arm: the Euler run of OpenFOAM against the solver without the ddt term."""
    assert run(pitz, euler=True, steady=True) > 1e-3

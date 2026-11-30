"""Schemes on the RAS models against OpenFOAM v2412. First a model other than k-omega SST: pitzDaily with
k-epsilon, its upper wall a symmetry patch and `limited corrected 0.33` laplacians, iterations 2 and 3 from
OpenFOAM's own iteration-1 fields (tests/data/pitzSymKE_t1.tgz; OpenFOAM's iterations in pitzSymKE_v2412.npz). The
limit, the symmetry patch and nut's zero-gradient patch value live in what the RAS models share, so this holds one
of them to it. Then the gradient limiter as the default scheme under k-omega SST."""
import re
import tarfile

import numpy as np

from ttfluid.solver.simple import SimpleFoam

from conftest import DATA, set_model


def run(case, corrected=False):
    set_model(case, "kEpsilon")
    b = case / "constant/polyMesh/boundary"
    b.write_text(re.sub(r"(upperWall\s*\{\s*type\s+)wall;\s*inGroups\s+1\(wall\);", r"\1symmetry;", b.read_text()))
    s = case / "system/fvSchemes"
    s.write_text(s.read_text().replace("default         Gauss linear corrected;", "default Gauss linear limited corrected 0.33;")
                 .replace("default         corrected;", "default limited corrected 0.33;"))
    with tarfile.open(DATA / "pitzSymKE_t1.tgz") as t:
        t.extractall(case / "0", filter="data")
    ref = np.load(DATA / "pitzSymKE_v2412.npz")
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    assert s.ops.lap_limit["epsilon"] == 0.33
    if corrected:
        s.ops.lap_limit, s.ops.sn_limit = dict.fromkeys(s.ops.lap_limit), dict.fromkeys(s.ops.sn_limit)
    worst = 0.0
    for it in (2, 3):
        s.iterate()
        for name, x in [("U", s.U), ("p", s.p)] + [(n, getattr(s.turb, n)) for n in s.turb.names()]:
            r = ref[f"{it}/{name}"]
            worst = max(worst, np.abs(x.internal - r).max() / np.abs(r).max())
    return worst


def test_k_epsilon_limited_symmetry_vs_openfoam(pitz):
    assert run(pitz) < 1e-8


def test_k_epsilon_solved_as_corrected_fails(pitz):
    """The arm: the same case with the limit dropped (plain corrected) is not OpenFOAM's answer."""
    assert run(pitz, corrected=True) > 1e-3


def run_default_limiter(case, u_only=False):
    """pitzDaily (k-omega SST), upper wall a symmetry patch, `limited corrected 0.33` laplacians and
    `gradSchemes default cellLimited Gauss linear 1`: every gradient is limited, those of p, k and omega too
    (tests/data/pitzSymGD_t1.tgz, pitzSymGD_v2412.npz)."""
    b = case / "constant/polyMesh/boundary"
    b.write_text(re.sub(r"(upperWall\s*\{\s*type\s+)wall;\s*inGroups\s+1\(wall\);", r"\1symmetry;", b.read_text()))
    s = case / "system/fvSchemes"
    s.write_text(s.read_text().replace("default         Gauss linear corrected;", "default Gauss linear limited corrected 0.33;")
                 .replace("default         corrected;", "default limited corrected 0.33;")
                 .replace("default         Gauss linear;", "default cellLimited Gauss linear 1;"))
    with tarfile.open(DATA / "pitzSymGD_t1.tgz") as t:
        t.extractall(case / "0", filter="data")
    ref = np.load(DATA / "pitzSymGD_v2412.npz")
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    assert s.ops.grad_limit == dict.fromkeys(("U", "p", "k", "omega"), 1.0)
    if u_only:
        s.ops.grad_limit = {"U": 1.0}
    worst = 0.0
    for it in (2, 3):
        s.iterate()
        for name, x in (("U", s.U), ("p", s.p), ("k", s.turb.k), ("omega", s.turb.omega), ("nut", s.turb.nut)):
            r = ref[f"{it}/{name}"]
            worst = max(worst, np.abs(x.internal - r).max() / np.abs(r).max())
    return worst


def test_default_gradient_limiter_vs_openfoam(pitz):
    assert run_default_limiter(pitz) < 1e-8


def test_default_gradient_limiter_on_u_alone_fails(pitz):
    """The arm: limiting grad(U) only, as a named `grad(U) cellLimited` entry would, is not OpenFOAM's answer."""
    assert run_default_limiter(pitz, u_only=True) > 1e-3

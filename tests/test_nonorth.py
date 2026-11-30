"""The non-orthogonal correction schemes against OpenFOAM v2412: `limited corrected 0.33`, its old spelling
`limited 0.5`, `uncorrected` and `orthogonal`, as laplacian and snGrad scheme, three laminar SIMPLE iterations on the 500-cell
channel sheared by 40 degrees (tests/data/sym40 with fvSchemes.<name>; OpenFOAM's fields in sym40_nonorth_v2412.npz). The cases limit grad(U), so ell."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import supported
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


def run(tmp_path, name, limit=None, correctors=0, ref_name=None, grad_k=None):
    """Worst relative max-norm error of U and p over the three iterations; `limit` overrides the case's coefficient,
    `correctors` is written as nNonOrthogonalCorrectors, `grad_k` overrides the gradient limiter's, `ref_name` names another OpenFOAM run to compare with."""
    case = tmp_path / "case"
    shutil.copytree(DATA / "sym40", case)
    shutil.copy(DATA / "sym40" / f"fvSchemes.{name}", case / "system/fvSchemes")
    f = case / "system/fvSolution"
    f.write_text(f.read_text().replace("nNonOrthogonalCorrectors 0;", f"nNonOrthogonalCorrectors {correctors};"))
    name = ref_name or name
    ref = np.load(DATA / "sym40_nonorth_v2412.npz")
    s = SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)
    if limit is not None:
        s.ops.lap_limit = dict.fromkeys(s.ops.lap_limit, limit)
        s.ops.sn_limit = dict.fromkeys(s.ops.sn_limit, limit)
    if grad_k is not None:
        s.ops.grad_limit = dict.fromkeys(s.ops.grad_limit, grad_k)
    worst = 0.0
    for it in (1, 2, 3):
        s.iterate()
        for f, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"{name}/{it}/{f}"]
            worst = max(worst, np.abs(x - r).max() / np.abs(r).max())
    return worst


@pytest.mark.parametrize("name", ["lim033", "lim05old", "uncorrected", "orthogonal"])
def test_vs_openfoam(tmp_path, name):
    assert run(tmp_path, name) < 1e-9


def test_gradient_limiter_coefficient(tmp_path):
    """grad(U) `cellLimited Gauss linear 0.5` on the limited 0.33 case, and the arm: the same OpenFOAM run against
    the solver with the coefficient 1 it had before."""
    assert run(tmp_path / "a", "gradlim05") < 1e-9
    assert run(tmp_path / "b", "gradlim05", grad_k=1.0) > 1e-3


def test_gradient_limiter_as_default(tmp_path):
    """`gradSchemes default cellLimited Gauss linear 1` limits every gradient, grad(p) included; the arm is the same
    OpenFOAM run against the solver limiting grad(U) alone."""
    assert run(tmp_path / "a", "graddef") < 1e-9
    assert run(tmp_path / "b", "lim033", ref_name="graddef") > 1e-6


def test_limited_linear_v(tmp_path):
    """div(phi,U) `bounded Gauss limitedLinearV 1` on the limited 0.33 case, and the arm: the same OpenFOAM run
    against the solver with linearUpwind."""
    assert run(tmp_path / "a", "llv") < 1e-9
    assert run(tmp_path / "b", "lim033", ref_name="llv") > 1e-3


def test_wrong_coefficient_fails(tmp_path):
    """The arm: the 0.33 case solved with the full correction (coefficient 1) is not OpenFOAM's answer."""
    assert run(tmp_path, "lim033", limit=1.0) > 1e-3


def test_two_correctors_vs_openfoam(tmp_path):
    """nNonOrthogonalCorrectors 2 on the limited 0.33 case: the p equation three times an iteration."""
    assert run(tmp_path, "lim033", correctors=2, ref_name="lim033-n2") < 1e-9


def test_no_corrector_is_not_two(tmp_path):
    """The arm: the same OpenFOAM run against the solver with no corrector."""
    assert run(tmp_path, "lim033", correctors=0, ref_name="lim033-n2") > 1e-3


def test_orthogonal_is_not_uncorrected(tmp_path):
    """The arm for orthogonal: solved as uncorrected (nonOrthDeltaCoeffs instead of 1 / |d|) it is not OpenFOAM's."""
    assert run(tmp_path, "orthogonal", limit=0.0) > 1e-3


def test_scheme_words():
    assert supported.sngrad_limit(["corrected"]) is None
    assert supported.sngrad_limit(["uncorrected"]) == 0.0
    assert supported.sngrad_limit(["limited", "corrected", 0.33]) == 0.33
    assert supported.sngrad_limit(["limited", 0.5]) == 0.5
    assert supported.sngrad_limit(["orthogonal"]) == "orthogonal"
    for bad in (["limited", "corrected", 1.5], ["limited"], ["faceCorrected"]):
        with pytest.raises(ValueError):
            supported.sngrad_limit(bad)

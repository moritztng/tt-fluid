"""The fp64 reference solver against OpenFOAM v2412 on pitzDaily: geometry, wall distance and SIMPLEC iterations."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import set_model
from ttfluid.solver.mesh import Mesh
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


def maxrel(x, ref):
    return np.abs(x - ref).max() / np.abs(ref).max()


def test_mesh_geometry(pitz, ref):
    m = Mesh(pitz)
    assert maxrel(m.C, ref["mesh/C"]) < 1e-12
    assert maxrel(m.V, ref["mesh/V"]) < 1e-12


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_laminar_simplec(pitz, ref, backend):
    s = SimpleFoam(pitz, turbulence=False, backend=backend, log=lambda *a, **k: None)
    for it in (1, 2, 3):
        s.iterate()
        assert maxrel(s.U.internal, ref[f"lam/{it}/U"]) < 1e-9
        assert maxrel(s.p.internal, ref[f"lam/{it}/p"]) < 1e-9


def test_wall_distance(pitz, ref):
    s = SimpleFoam(pitz, log=lambda *a, **k: None)
    assert maxrel(s.turb.y, ref["mesh/wallDistance"]) < 1e-5


@pytest.mark.parametrize("backend", ["face", "ell"])
def test_sst_from_openfoam_state(pitz, ref, backend):
    """k-omega SST SIMPLEC iterations 2 and 3 started from OpenFOAM's own iteration-1 fields (tests/data/sst_t1)."""
    for f in (DATA / "sst_t1").iterdir():
        shutil.copy(f, pitz / "0" / f.name)
    s = SimpleFoam(pitz, backend=backend, log=lambda *a, **k: None)
    for it in (2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal), ("k", s.turb.k.internal),
                        ("omega", s.turb.omega.internal), ("nut", s.turb.nut.internal)):
            assert maxrel(x, ref[f"tight/{it}/{name}"]) < 1e-8, (it, name)


def _model_steps(pitz, ref, model, backend, its=(2, 3)):
    """Worst relative error of each field over SIMPLEC iterations started from OpenFOAM's own iteration-1 fields
    (tests/data/<model>_t1), against OpenFOAM's. Not from 0/: there the transported fields are uniform, the
    limitedLinear limiter of a face is 0 or 1 by the sign of the round-off in a zero gradient, and OpenFOAM's first
    step is not reproducible by anyone summing in another order."""
    set_model(pitz, model)
    s = SimpleFoam(pitz, backend=backend, log=lambda *a, **k: None)
    worst = {}
    for it in its:
        s.iterate()
        for f in s.fields():
            worst[f.name] = max(worst.get(f.name, 0.0), maxrel(f.internal, ref[f"{model}/{it}/{f.name}"]))
    return worst


@pytest.mark.parametrize("backend", ["face", "ell"])
@pytest.mark.parametrize("model", ["kEpsilon", "realizableKE", "SpalartAllmaras"])
def test_model_from_openfoam_state(pitz, models_ref, model, backend):
    """The pitzDaily tutorial with each RAS model: SIMPLEC iterations 2 and 3 against OpenFOAM v2412. The tutorial
    ships kEpsilon; for SpalartAllmaras its 0/nuTilda is 1e-4 at the inlet and inside, 0 on the walls, and nut takes
    nutUSpaldingWallFunction there (tests/data/SpalartAllmaras_t1 carries the patch types). The reference of
    realizableKE and SpalartAllmaras is OpenFOAM restarted from its own time 1, not its continuous run: start-up
    recomputes nut (validate()), which moves it by 1e-5 where it depends on its own previous value (the Spalding
    Newton stops at tolerance 0.01) or on a gradient of U taken at another point of the iteration."""
    worst = _model_steps(pitz, models_ref, model, backend)
    assert max(worst.values()) < 1e-9, worst


@pytest.mark.parametrize("model,const,wrong", [("kEpsilon", "C2", 1.90), ("realizableKE", "A0", 4.1), ("SpalartAllmaras", "Cb1", 0.134)])
def test_model_constant_is_graded(pitz, models_ref, monkeypatch, model, const, wrong):
    """The gate can fail: one model constant off by about 1 % puts iteration 2 far outside the tolerance."""
    from ttfluid.solver import turbulence
    monkeypatch.setattr(turbulence.MODELS[model], const, wrong)
    worst = _model_steps(pitz, models_ref, model, "ell", its=(2,))
    assert max(worst.values()) > 1e-5, worst


@pytest.mark.parametrize("steps,ok", [(5, True), (3, False)])
def test_cos_third_acos(steps, ok):
    """realizableKE's cos(acos(x) / 3) without trigonometry, against numpy's in long double; too few Newton steps fail."""
    from ttfluid.solver.turbulence import _cos_third_acos
    x = np.clip(np.concatenate([np.linspace(-1, 1, 200001), -1 + np.logspace(-17, 0, 500), 1 - np.logspace(-17, 0, 500)]), -1, 1)
    err = np.abs(_cos_third_acos(x, steps) - np.cos(np.arccos(x.astype(np.longdouble)) / 3)).max()
    assert (err < 1e-15) == ok, err
    if ok:
        x32 = x.astype(np.float32)
        assert _cos_third_acos(x32).dtype == np.float32
        assert np.abs(_cos_third_acos(x32) - np.cos(np.arccos(x32.astype(np.longdouble)) / 3)).max() < 2e-7

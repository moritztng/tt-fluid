"""pressureInletOutletVelocity with flow entering and leaving through one patch, against OpenFOAM v2412: the porous
simpleCar case of test_porosity.py (shipped coefficients, laminar, every solve to 1e-13) with its upper wall turned into
an open patch (pressureInletOutletVelocity, p fixed 0). OpenFOAM's flux enters through 131, 128 and 128 of that patch's
225 faces after iterations 1, 2 and 3 (tests/data/simpleCarOpen_v2412.npz)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"
P = fields.PressureInletOutletVelocity


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA / "simpleCarOpen_v2412.npz")


def make(tmp_path):
    c = tmp_path / "simpleCarOpen"
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / "system/fvOptions.shipped", c / "system/fvOptions")
    for f in ("0/U", "0/p", "constant/polyMesh/boundary"):
        shutil.copy(c / (f + ".open"), c / f)
    return c


def run(case, ref):
    s = SimpleFoam(case, turbulence=False, backend="ell", log=lambda *a, **k: None)
    err, inflow = 0.0, []
    for it in (1, 2, 3):
        s.iterate()
        for name, x in (("U", s.U.internal), ("p", s.p.internal)):
            r = ref[f"open/{it}/{name}"]
            err = max(err, np.abs(x - r).max() / np.abs(r).max())
        # the outlet (all outflow) and the open patch carry the same conditions and are merged into one run
        name = next((new for new, parts in s.mesh.merged.items() if "upperWall" in [n for n, _ in parts]), "upperWall")
        inflow.append(int((s.ops.patch_flux(s.phi, name) < 0).sum()))
    return err, inflow


def test_open_patch(tmp_path, ref):
    err, inflow = run(make(tmp_path), ref)
    assert inflow == [int((ref[f"open/{it}/phi_top"] < 0).sum()) for it in (1, 2, 3)] == [131, 128, 128]
    assert err < 1e-9


def test_arm_zero_gradient_everywhere(tmp_path, ref, monkeypatch):
    """The condition without its inflow side (what this patch type was before) misses OpenFOAM."""
    monkeypatch.setattr(P, "_w", lambda self: None)
    assert run(make(tmp_path), ref)[0] > 1e-4


def test_arm_inflow_fixed_to_zero(tmp_path, ref, monkeypatch):
    """Inflow faces with the whole velocity fixed to zero, not only its tangential part."""
    monkeypatch.setattr(P, "_tangential", lambda self: self.internal())
    assert run(make(tmp_path), ref)[0] > 1e-4


def test_tangential_velocity_refused(tmp_path):
    c = make(tmp_path)
    u = (c / "0/U").read_text().replace("type pressureInletOutletVelocity;",
                                        "type pressureInletOutletVelocity; tangentialVelocity uniform (1 0 0);")
    (c / "0/U").write_text(u)
    with pytest.raises(NotImplementedError, match="tangentialVelocity"):
        SimpleFoam(c, turbulence=False, backend="ell", log=lambda *a, **k: None)

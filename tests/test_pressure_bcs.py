"""outletInlet and fixedFluxPressure on the pressure against OpenFOAM v2412, porous simpleCar case of test_porosity.py
(shipped coefficients, laminar, every solve to 1e-13, iteration 2; tests/data/simpleCarPressureBCs_v2412.npz).

outletInlet: the open upper patch of test_inlet_outlet.py with p outletInlet (outletValue 0) on it.
fixedFluxPressure: every zeroGradient pressure patch a fixedFluxPressure whose file says gradient 5 and value 0.3,
so the file's value, its fading under p.relax() and the gradient set by the pressure equation all show."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"
EDIT = {"outletInlet": ("0/p.open", "upperWall { type fixedValue; value uniform 0; }",
                        "upperWall { type outletInlet; outletValue uniform 0; value uniform 0; }"),
        "fixedFluxPressure": ("0/p", "zeroGradient;", "fixedFluxPressure; gradient uniform 5; value uniform 0.3;")}


def make(tmp_path, kind):
    c = tmp_path / kind
    shutil.copytree(DATA / "simpleCarPorous", c)
    shutil.copy(c / "system/fvOptions.shipped", c / "system/fvOptions")
    if kind == "outletInlet":
        for f in ("0/U", "constant/polyMesh/boundary"):
            shutil.copy(c / (f + ".open"), c / f)
    src, old, new = EDIT[kind]
    text = (c / src).read_text()
    assert old in text
    (c / "0/p").write_text(text.replace(old, new))
    return c


def worst(tmp_path, kind):
    s = SimpleFoam(make(tmp_path, kind), turbulence=False, backend="ell", log=lambda *a, **k: None)
    s.iterate()
    s.iterate()
    r = np.load(DATA / "simpleCarPressureBCs_v2412.npz")
    return max(np.abs(x - r[f"{kind}/2/{n}"]).max() / np.abs(r[f"{kind}/2/{n}"]).max()
               for n, x in (("U", s.U.internal), ("p", s.p.internal)))


@pytest.mark.parametrize("kind", list(EDIT))
def test_against_openfoam(tmp_path, kind):
    assert worst(tmp_path, kind) < 1e-9


def _switched_as_inlet_outlet(monkeypatch):
    monkeypatch.setattr(fields.OutletInlet, "_fraction", fields.InletOutlet._fraction)


def _file_gradient_kept(monkeypatch):
    monkeypatch.setattr(fields.FixedFluxPressure, "set_flux_gradient", lambda self, *a: None)


def _patch_value_not_relaxed(monkeypatch):
    monkeypatch.setattr(fields.FixedFluxPressure, "relax", lambda self, prev, alpha: self.evaluate())


@pytest.mark.parametrize("arm, kind", [(_switched_as_inlet_outlet, "outletInlet"), (_file_gradient_kept, "fixedFluxPressure"),
                                       (_patch_value_not_relaxed, "fixedFluxPressure")])
def test_broken_arms_fail(tmp_path, monkeypatch, arm, kind):
    arm(monkeypatch)
    assert worst(tmp_path, kind) > 1e-3

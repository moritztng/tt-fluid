"""freestreamVelocity, freestreamPressure and freestream against OpenFOAM v2412 on the airFoil2D tutorial as shipped
(Spalart-Allmaras, 10720 cells; every solve to 1e-13, iteration 2; tests/data/airFoil2D_v2412.npz)."""
import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import fields
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


def make(tmp_path):
    case = tmp_path / "airFoil2D"
    shutil.copytree(DATA / "airFoil2D", case)
    for z in (case / "constant/polyMesh").glob("*.gz"):
        z.with_suffix("").write_bytes(gzip.decompress(z.read_bytes()))
        z.unlink()
    return case


def worst(case):
    s = SimpleFoam(case, backend="ell", log=lambda *a, **k: None)
    s.iterate()
    s.iterate()
    r = np.load(DATA / "airFoil2D_v2412.npz")
    got = {"U": s.U, "p": s.p, "nuTilda": s.turb.nuTilda, "nut": s.turb.nut}
    return max(np.abs(f.internal - r[f"2/{n}"]).max() / np.abs(r[f"2/{n}"]).max() for n, f in got.items())


def test_airfoil_as_shipped(tmp_path):
    assert worst(make(tmp_path)) < 1e-9


def _assignable(monkeypatch):
    """HbyA's patch value taken from the cell, as on an inletOutlet patch."""
    monkeypatch.setattr(fields.FreestreamVelocity, "assignable", True)


def _not_relaxed(monkeypatch):
    """The pressure's patch value evaluated again after p.relax() instead of relaxed with it."""
    monkeypatch.setattr(fields.FreestreamPressure, "relax", lambda self, prev, alpha: self.evaluate())


def _by_flux_sign(monkeypatch):
    """Both conditions switched on the sign of the flux instead of blended by the flow direction."""
    for c in (fields.FreestreamVelocity, fields.FreestreamPressure):
        monkeypatch.setattr(c, "_fraction", fields.InletOutlet._fraction)


@pytest.mark.parametrize("arm", [_assignable, _not_relaxed, _by_flux_sign])
def test_broken_arms_fail(tmp_path, monkeypatch, arm):
    arm(monkeypatch)
    assert worst(make(tmp_path)) > 1e-7


@pytest.mark.parametrize("name, old, new, word", [
    ("p", "freestreamValue $internalField;", "freestreamValue $internalField; supersonic true;", "supersonic"),
    ("nuTilda", "freestreamValue $internalField;", "freestreamBC { type fixedValue; value uniform 0; } value uniform 0;",
     "freestreamBC")])
def test_unsupported_forms_are_refused(tmp_path, name, old, new, word):
    case = make(tmp_path)
    f = case / "0" / name
    f.write_text(f.read_text().replace(old, new))
    with pytest.raises(NotImplementedError, match=word):
        SimpleFoam(case, backend="ell", log=lambda *a, **k: None)

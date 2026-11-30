"""rhoSimpleFoam against OpenFOAM v2412: one iteration of aerofoilNACA0012 (Mach 0.72, kOmegaSST, energy in e) from
OpenFOAM's own iteration 20 to its iteration 21, both sides at 1e-14 linear tolerances (tests/data/aerofoilNACA0012 is
the tutorial with those tolerances and OpenFOAM's iteration-20 fields as 0/). Two broken arms show the gate can fail."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_simple
from ttfluid.solver.foamio import read_field
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "aerofoilNACA0012"
BAR = 1e-9


def _step(arm=None, monkeypatch=None):
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_simple.RhoSimpleFoam)
    # A continuing OpenFOAM run keeps nut's patch values of the last correctNut. A restart recomputes them from a
    # patch gradient taken before the first evaluate, which differs on 12 freestream faces: take the file's.
    d = read_field(CASE / "0/nut")
    for name, bc in s.turb.nut.bc.items():
        parts = [q for q, _ in s.mesh.merged[name]] if name in s.mesh.merged else [name]
        v = np.concatenate([np.atleast_1d(np.asarray(d["boundary"][q]["value"], float)) for q in parts])
        bc.value = np.broadcast_to(v, bc.value.shape).copy()
    if arm == "Prt":      # the turbulent Prandtl number of the tutorial is the default 1
        s.Prt = 0.85
    if arm == "work":     # the energy equation without its pressure work: div(phi, K) instead of div(phi, K + p / rho)
        monkeypatch.setattr(s.thermo, "work", False)
    s.iterate()
    ref = np.load(DATA / "aerofoilNACA0012_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal, "e": s.thermo.he.internal, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal, "alphat": s.alphat()[0]}
    err = {}
    for name, v in got.items():
        r = ref[name]
        if name == "U":      # the mesh is one cell thick in y
            v, r = v[:, [0, 2]], r[:, [0, 2]]
        err[name] = np.abs(v - r).max() / (np.ptp(r) if name == "p" else np.abs(r).max())
    return err


def test_one_iteration_matches_openfoam():
    err = _step()
    assert max(err.values()) < BAR, err


@pytest.mark.parametrize("arm,field,least", [("Prt", "e", 1e-5), ("work", "e", 1e-3)])
def test_a_wrong_energy_equation_fails_the_bar(monkeypatch, arm, field, least):
    err = _step(arm, monkeypatch)
    assert err[field] > least, err

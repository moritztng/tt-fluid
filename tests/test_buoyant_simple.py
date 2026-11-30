"""buoyantSimpleFoam against OpenFOAM v2412: one iteration of buoyantCavity (a closed cavity between a hot and a cold
wall, kOmegaSST, energy in h, gravity through p_rgh) on 12 x 48 x 6 cells, from OpenFOAM's own iteration 100 to its
iteration 101 with every linear solve at 1e-14 (tests/data/buoyantCavity; p_rgh by PCG, which reaches that).

The bar is 1e-6, not the 1e-9 of the other solvers: p_rgh sits at 1e5 Pa and its system has no fixed value, so two
converged OpenFOAM solves of the same iteration with different preconditioners differ by 1.6e-7 themselves (measured
on the tutorial mesh, DIC against diagonal PCG). Two broken arms show the gate can fail."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_simple
from ttfluid.solver.foamio import read_field
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "buoyantCavity"
BAR = 1e-6


def _step(arm=None):
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_simple.BuoyantSimpleFoam)
    d = read_field(CASE / "0/nut")      # a continuing run keeps nut's patch values (see test_rho_simple)
    for name, bc in s.turb.nut.bc.items():
        parts = s.mesh.merged[name] if name in s.mesh.merged else [(name, bc.value.size)]
        bc.value = np.concatenate([np.broadcast_to(np.asarray(d["boundary"][q]["value"], float), (n,)) for q, n in parts])
    if arm == "work":         # the energy equation without the work of gravity, rho (U . g)
        s._energy_source = lambda: 0.0
    if arm == "buoyancy":     # the pressure equation without the buoyancy flux
        s.ghf = 0 * s.ghf
    s.iterate()
    ref = np.load(DATA / "buoyantCavity_v2412.npz")
    got = {"U": s.U.internal, "p_rgh": s.p.internal, "p": s.thermo.p.internal, "h": s.thermo.he.internal,
           "T": s.thermo.T.internal, "rho": s.rho, "k": s.turb.k.internal, "omega": s.turb.omega.internal,
           "nut": s.turb.nut.internal, "alphat": s.alphat()[0]}
    return {name: np.abs(v - ref[name]).max() / (np.ptp(ref[name]) if name in ("p", "p_rgh", "h", "T") else np.abs(ref[name]).max())
            for name, v in got.items()}


def test_one_iteration_matches_openfoam():
    err = _step()
    assert max(err.values()) < BAR, err
    assert max(err[n] for n in ("h", "T", "rho")) < 1e-11, err      # solved before the pressure: no such floor


@pytest.mark.parametrize("arm,field,least", [("work", "h", 1e-5), ("buoyancy", "U", 1e-3)])
def test_a_wrong_buoyancy_term_fails_the_bar(arm, field, least):
    err = _step(arm)
    assert err[field] > least, err


def test_the_device_precision_is_refused_by_name():
    with pytest.raises(NotImplementedError, match="float64 host solver only"):
        open_case(CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None)

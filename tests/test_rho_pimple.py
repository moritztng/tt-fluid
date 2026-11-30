"""rhoPimpleFoam against OpenFOAM v2412: two time steps of the tutorial RAS/cavity (kOmegaSST, energy in h, Euler, two
PISO correctors) from OpenFOAM's own state at 0.5 s, both sides at 1e-14 linear tolerances (tests/data/rhoPimpleCavity is
the tutorial with those tolerances and that state as 0/). OpenFOAM against itself with another preconditioner in the
pressure solve differs after two steps by U 9.4e-10, k 2.0e-9, rho 1.5e-11 and 3.3e-5 of the pressure's 0.06 Pa range,
so the bar is five to ten times that. Broken arms show the gate can fail."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_pimple
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "rhoPimpleCavity"
BAR = {"U": 1e-8, "h": 1e-8, "T": 1e-8, "rho": 1e-10, "k": 1e-8, "omega": 1e-8, "nut": 1e-8, "p": 2.5e-4, "dpdt": 1e-2}


def _steps(n=2, arm=None):
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    assert isinstance(s, rho_pimple.RhoPimpleFoam)
    if arm == "dpdt":       # the enthalpy equation without the pressure's time derivative
        type(s).dpdt = property(lambda self: 0.0, lambda self, v: None)
    if arm == "psi":        # the pressure equation without psi ddt(p): incompressible in the correction
        s._p_ddt = lambda pEqn: None
    if arm == "K":          # the kinetic energy's time derivative against the K of the state the run started from
        s._K = 0.5 * rho_pimple._sqr(s.U.internal)
    try:
        for _ in range(n):
            s.step()
    finally:
        if arm == "dpdt":
            del type(s).dpdt
    ref = np.load(DATA / "rhoPimpleCavity_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal, "h": s.thermo.he.internal, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "omega": s.turb.omega.internal, "nut": s.turb.nut.internal, "dpdt": s.dpdt}
    err = {}
    for name, v in got.items():
        r = ref[f"{name}_{n}"]
        if name == "U":      # the mesh is one cell thick in z
            v, r = v[:, :2], r[:, :2]
        err[name] = np.abs(v - r).max() / (np.ptp(r) if name == "p" else np.abs(r).max())
    return err


@pytest.mark.parametrize("n", [1, 2])
def test_time_steps_match_openfoam(n):
    err = _steps(n)
    assert all(err[k] < BAR[k] for k in BAR), err


@pytest.mark.parametrize("arm,field", [("dpdt", "h"), ("psi", "p"), ("K", "h")])
def test_a_wrong_equation_fails_the_bar(arm, field):
    err = _steps(2, arm)
    assert err[field] > 10 * BAR[field], err


def test_the_device_program_refuses_the_solver():
    from ttfluid.resident import program
    s = open_case(CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
    with pytest.raises(NotImplementedError, match="host solver only"):
        program.build(s)

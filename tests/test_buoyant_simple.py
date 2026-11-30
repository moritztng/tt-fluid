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


def _three(monkeypatch, **kw):
    monkeypatch.setattr(rho_simple.BuoyantSimpleFoam, "device", True)
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None, **kw)
    for _ in range(3):
        s.iterate()
    return {"U": np.asarray(s.U.internal, float), "T": np.asarray(s.thermo.T.internal, float), "p_rgh": _p_rgh(s)}


def _p_rgh(s):
    """The absolute p_rgh of a solver that may hold it less a level and less the closed volume's climb."""
    f = lambda v: np.asarray(v, np.float64)
    held, c = f(s.p.internal), int(np.argmax(s._hot))
    return held + s.p_offset + (f(s.thermo.p.internal) - f(s.rho) * f(s.gh) - held)[c]


def test_single_precision_needs_the_gauge_pressure(monkeypatch):
    """p and p_rgh held less the case's level (the float32 default) follow float64; held absolute, float32 loses the
    1 Pa that drives the flow under the 1e5 Pa level. In float64 the two forms agree to the pressure solve's floor."""
    ref = _three(monkeypatch)
    err = lambda got: {n: np.abs(got[n] - r).max() / (np.ptp(r) if n != "U" else np.abs(r).max()) for n, r in ref.items()}
    gauge64 = err(_three(monkeypatch, p_offset=1e5))
    assert max(gauge64.values()) < 1e-5, gauge64
    gauge32 = err(_three(monkeypatch, dtype=np.float32))
    assert max(gauge32.values()) < 5e-2, gauge32
    absolute32 = err(_three(monkeypatch, dtype=np.float32, p_offset=0.0))
    assert absolute32["U"] > 1, absolute32


def test_a_device_state_gets_its_pressure_level_back(monkeypatch):
    monkeypatch.setattr(rho_simple.BuoyantSimpleFoam, "device", True)
    host = open_case(CASE, backend="ell", log=lambda *a, **k: None)
    dev = open_case(CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
    state = {"p": dev.thermo.p.internal, "rho": dev.rho, "p_rgh": dev.p.internal}
    level = host.state_levels(state)
    assert dev.p_offset > 9e4 and dev.state_levels(state) == {"p_rgh": 0.0, "p": 0.0}
    for f, g in ((host.p, dev.p), (host.thermo.p, dev.thermo.p)):
        assert np.abs(g.internal + level[f.name] - f.internal).max() < 0.02      # float32 of a field 1 Pa wide
        assert np.abs(g.internal - f.internal).max() > 9e4


def test_single_precision_keeps_the_climb_of_a_closed_volume_out_of_p_rgh(monkeypatch):
    """The cavity is closed, so its pressure climbs as it warms (40 Pa in ten iterations here, more than 1000 Pa in
    the tutorial) while p_rgh spans 1 Pa. The float32 solver gives the climb to p alone and holds p_rgh within that
    span; handed the climb as OpenFOAM hands it, the field loses the digits its gradient needs."""
    monkeypatch.setattr(rho_simple.BuoyantSimpleFoam, "device", True)

    def run(n=10, level=None, **kw):
        s = open_case(CASE, backend="ell", log=lambda *a, **k: None, **kw)
        if level is not None:
            s.level = level
        for _ in range(n):
            s.iterate()
        return s

    host, dev, fed = run(), run(dtype=np.float32), run(dtype=np.float32, level=False)
    assert np.abs(dev.p.internal).max() < 2 and np.mean(dev.thermo.p.internal) > 20
    assert abs(np.mean(_p_rgh(dev) - host.p.internal)) < 0.05
    assert np.abs(fed.p.internal).max() > 20      # the arm that feeds the climb back into p_rgh


def test_the_device_precision_is_refused_by_name():
    with pytest.raises(NotImplementedError, match="float64 host solver only"):
        open_case(CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None)

"""rhoSimpleFoam against OpenFOAM v2412 on squareBend as the tutorial sets it: the transonic pressure equation,
SIMPLEC (`consistent yes`), a mass-flow inlet, kEpsilon with wall functions, heRhoThermo and Sutherland transport. One
iteration from OpenFOAM's own iteration 1 to its iteration 2, both sides at 1e-14 linear tolerances.
tests/data/squareBend is the tutorial on a 1,775-cell mesh with those tolerances and OpenFOAM's iteration-1 fields as
0/. Four broken arms show the gate can fail."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import rho_simple, supported
from ttfluid.solver.foamio import read_field
from ttfluid.solver.pimple import open_case

DATA = Path(__file__).parent / "data"
CASE = DATA / "squareBend"
BAR = 1e-9


def _step(arm=None, **kw):
    s = open_case(CASE, backend="ell", log=lambda *a, **k: None, **kw)
    assert isinstance(s, rho_simple.RhoSimpleFoam)
    d = read_field(CASE / "0/nut")      # a continuing run keeps nut's patch values of its last correctNut
    for name, bc in s.turb.nut.bc.items():
        v = np.atleast_1d(np.asarray(d["boundary"][name]["value"], float))
        bc.value = np.broadcast_to(v, bc.value.shape).copy()
    if arm == "Ts":           # Sutherland's temperature of the tutorial is 116 K
        s.thermo.Ts = 110.4
        s.thermo.correct()
    if arm == "inlet":        # the inlet velocity from the density of each face instead of the patch's mass flow
        b = s.U.bc["inlet"]
        b.update_coeffs = lambda: setattr(b, "value", b.target / b.rho()[:, None])
    if arm == "simple":       # SIMPLE's corrector on a case that asks for SIMPLEC
        s.consistent = False
    if arm == "subsonic":     # the pressure equation without the convection of p
        s.transonic = False
    s.iterate()
    ref = np.load(DATA / "squareBend_v2412.npz")
    got = {"U": s.U.internal, "p": s.p.internal + s.p_offset, "e": s.thermo.he.internal, "T": s.thermo.T.internal, "rho": s.rho,
           "k": s.turb.k.internal, "epsilon": s.turb.epsilon.internal, "nut": s.turb.nut.internal,
           "alphat": s.alphat()[0]}
    return {name: np.abs(v - ref[name]).max() / (np.ptp(ref[name]) if name == "p" else np.abs(ref[name]).max())
            for name, v in got.items()}


def test_one_iteration_matches_openfoam():
    err = _step()
    assert max(err.values()) < BAR, err


def test_the_pressure_held_less_a_level_gives_the_same_iteration():
    """p_offset (what a single-precision run holds the pressure against) enters the transonic equation through the
    convection of p: the level's part is a source."""
    err = _step(p_offset=1.0e5)
    assert max(err.values()) < BAR, err


@pytest.mark.parametrize("arm,field,least", [("Ts", "e", 1e-7), ("inlet", "U", 1e-4), ("simple", "p", 1e-5),
                                             ("subsonic", "p", 1e-4)])
def test_a_wrong_piece_fails_the_bar(arm, field, least):
    err = _step(arm=arm)
    assert err[field] > least, err


def test_transonic_with_another_convection_scheme_for_p_is_refused(tmp_path):
    case = Path(shutil.copytree(CASE, tmp_path / "squareBend"))
    f = case / "system/fvSchemes"
    text = f.read_text()
    assert "div(phid,p)         Gauss upwind;" in text
    f.write_text(text.replace("div(phid,p)         Gauss upwind;", "div(phid,p)         Gauss linear;"))
    with pytest.raises(supported.Refused, match=r"div\(phid,p\) Gauss linear"):
        open_case(case, backend="ell", log=lambda *a, **k: None)

"""Regression and parity tests for VOF (interFoam) and transient incompressible (icoFoam/pisoFoam) perf optimizations."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver.inter import InterFoam, mules_limit, mules_limit_ell
from ttfluid.solver.mesh import Mesh
from ttfluid.solver.ops import EllOps
from ttfluid.solver.pimple import PimpleFoam, apply_orthogonal_fastpath, is_orthogonal_mesh
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
QUIET = dict(log=lambda *a, **k: None)


def _maxrel(x, ref):
    return float(np.abs(x - ref).max() / max(np.abs(ref).max(), 1e-30))


def _dam_case(tmp_path, deltaT=0.0005, state=None):
    case = tmp_path / "damBreak"
    shutil.copytree(ROOT / "cases" / "damBreak", case)
    shutil.copy(DATA / "fvSolution.damBreak.tight", case / "system" / "fvSolution")
    ctl = case / "system" / "controlDict"
    s = re.sub(r"adjustTimeStep\s+yes", "adjustTimeStep no", ctl.read_text())
    ctl.write_text(re.sub(r"deltaT\s+\S+;", f"deltaT {deltaT};", s, count=1))
    if state is not None:
        for f in state.iterdir():
            shutil.copy(f, case / "0" / f.name)
    return case


def _cavity_case(tmp_path):
    case = tmp_path / "cavity"
    shutil.copytree(ROOT / "cases" / "cavity", case)
    shutil.copy(DATA / "fvSolution.cavity.tight", case / "system" / "fvSolution")
    return case


def test_orthogonal_fastpath_detection_and_guard(tmp_path):
    """Orthogonal Cartesian meshes promote lap/sn schemes; non-orthogonal meshes keep their schemes."""
    m = Mesh(ROOT / "cases" / "cavity")
    ops = EllOps(m, np.float64)
    ops.lap_limit["p"] = None
    ops.sn_limit["p"] = None
    assert is_orthogonal_mesh(m, ops)
    assert apply_orthogonal_fastpath(m, ops, ("p",))
    assert ops.lap_limit["p"] == "orthogonal"
    assert ops.sn_limit["p"] == "orthogonal"

    # Perturb nonOrthCorrectionVectors -> must NOT promote
    m2 = Mesh(ROOT / "cases" / "cavity")
    m2.nonOrthCorrectionVectors = m2.nonOrthCorrectionVectors.copy()
    m2.nonOrthCorrectionVectors[0, 0] = 1e-3 * float(np.max(np.abs(m2.nonOrthDeltaCoeffs)))
    ops2 = EllOps(m2, np.float64)
    ops2.lap_limit["p"] = None
    ops2.sn_limit["p"] = None
    assert not is_orthogonal_mesh(m2, ops2)
    assert not apply_orthogonal_fastpath(m2, ops2, ("p",))
    assert ops2.lap_limit["p"] is None
    assert ops2.sn_limit["p"] is None


def test_interfoam_dambreak_parity_and_vof_conservation(tmp_path):
    """Optimized InterFoam (ell) matches OpenFOAM v2412 fp64 and preserves alpha bounds and volume."""
    ref = np.load(DATA / "damBreak_v2412.npz")
    case = _dam_case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    s = InterFoam(case, backend="ell", **QUIET)
    assert s.ops.lap_limit["p_rgh"] == "orthogonal"
    assert s.ops.sn_limit["p_rgh"] == "orthogonal"
    vol0 = float((s.mesh.V * s.alpha.internal).sum())
    for t in ("0.2005", "0.201"):
        s.step()
        assert _maxrel(s.alpha.internal, ref[f"{t}/alpha.water"]) < 1e-9
        assert _maxrel(s.U.internal, ref[f"{t}/U"]) < 1e-9
        assert _maxrel(s.p_rgh.internal, ref[f"{t}/p_rgh"]) < 1e-9
        assert float(s.alpha.internal.min()) >= -1e-6
        assert float(s.alpha.internal.max()) <= 1.0 + 1e-6
    vol1 = float((s.mesh.V * s.alpha.internal).sum())
    assert abs(vol1 - vol0) / vol0 < 1e-3


def test_mules_limit_ell_matches_face_reference(tmp_path):
    """Optimized mules_limit_ell (iter-0 shortcut + precomputed reciprocals) matches face mules_limit."""
    case = _dam_case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    sf = InterFoam(case, backend="face", **QUIET)
    se = InterFoam(case, backend="ell", **QUIET)
    rDt = 1.0 / sf.deltaT
    un_f = sf.ops.scheme_flux(sf.phi, sf.alpha, None)
    un_e = se.ops.scheme_flux(se.phi, se.alpha, None)
    corr_f = sf.ops.scheme_flux(sf.phi, sf.alpha, sf.alphar) - un_f
    corr_e = se.ops.scheme_flux(se.phi, se.alpha, se.alphar) - un_e
    lam_f = mules_limit(sf.mesh, rDt, sf.alpha, un_f.b, corr_f, sf.nLimiterIter)
    lam_e = mules_limit_ell(
        se.ops, rDt, se.alpha.internal, {k: b.value for k, b in se.alpha.bc.items()},
        {k: b.fixes_value for k, b in se.alpha.bc.items()}, un_e, corr_e, se.nLimiterIter,
    )
    e = se.ops.e
    own = e.internal & (e.side > 0)
    lam_e_int = np.empty(se.mesh.nInternalFaces)
    lam_e_int[e.face[own]] = lam_e[own]
    assert float(np.abs(lam_e_int - lam_f.i).max()) < 1e-13


def test_pimple_piso_hoist_matches_uncached_simple_correct_pressure(tmp_path):
    """PimpleFoam PISO-invariant hoisting matches SimpleFoam.correct_pressure and OpenFOAM v2412 fp64."""
    ref = np.load(DATA / "cavity_v2412.npz")
    c1 = _cavity_case(tmp_path / "opt")
    c2 = _cavity_case(tmp_path / "base")
    s_opt = PimpleFoam(c1, backend="ell", **QUIET)
    s_base = PimpleFoam(c2, backend="ell", **QUIET)
    # Force s_base through SimpleFoam.correct_pressure (uncached reference path)
    s_base.correct_pressure = lambda UEqn, res, ddt_corr=None, name="p": SimpleFoam.correct_pressure(
        s_base, UEqn, res, ddt_corr, name
    )
    assert s_opt.ops.lap_limit["p"] == "orthogonal"
    assert s_opt.ops.lap_limit["U"] == "orthogonal"
    for t in ("0.005", "0.01", "0.015"):
        s_opt.step()
        s_base.step()
        assert _maxrel(s_opt.U.internal, s_base.U.internal) < 1e-13
        assert _maxrel(s_opt.p.internal, s_base.p.internal) < 1e-13
        assert _maxrel(s_opt.U.internal, ref[f"{t}/U"]) < 1e-9
        assert _maxrel(s_opt.p.internal, ref[f"{t}/p"]) < 1e-9


def test_zero_em_dashes_in_vof_ico_modules():
    """Enforce zero em dashes in modified VOF/PISO modules and this test."""
    for rel in ("ttfluid/solver/inter.py", "ttfluid/solver/pimple.py", "tests/test_vof_ico_perf.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

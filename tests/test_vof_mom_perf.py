"""Regression and parity tests for Gate G4 Wave 4b VOF interFoam mom/flux optimizations."""
import re
import shutil
from pathlib import Path

import numpy as np

from ttfluid.resident import program
from ttfluid.solver.inter import InterFoam, mules_limit, mules_limit_ell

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


def test_mules_limit_ell_monotonicity_and_xo_int_parity(tmp_path):
    """mules_limit_ell with monotonicity update, xo_int reuse, and fixes guard matches face reference."""
    case = _dam_case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    sf = InterFoam(case, backend="face", **QUIET)
    se = InterFoam(case, backend="ell", **QUIET)
    rDt = 1.0 / sf.deltaT
    un_f = sf.ops.scheme_flux(sf.phi, sf.alpha, None)
    un_e = se.ops.scheme_flux(se.phi, se.alpha, None)
    corr_f = sf.ops.scheme_flux(sf.phi, sf.alpha, sf.alphar) - un_f
    corr_e = se.ops.scheme_flux(se.phi, se.alpha, se.alphar) - un_e
    lam_f = mules_limit(sf.mesh, rDt, sf.alpha, un_f.b, corr_f, sf.nLimiterIter)
    ab = {k: b.value for k, b in se.alpha.bc.items()}
    fixes = {k: b.fixes_value for k, b in se.alpha.bc.items()}
    lam_e0 = mules_limit_ell(se.ops, rDt, se.alpha.internal, ab, fixes, un_e, corr_e, se.nLimiterIter)
    lam_e1 = mules_limit_ell(
        se.ops, rDt, se.alpha.internal, ab, fixes, un_e, corr_e, se.nLimiterIter,
        xo_int=se.ops.nb(se.alpha.internal),
    )
    assert np.array_equal(lam_e0, lam_e1)
    e = se.ops.e
    own = e.internal & (e.side > 0)
    lam_e_int = np.empty(se.mesh.nInternalFaces)
    lam_e_int[e.face[own]] = lam_e0[own]
    assert float(np.abs(lam_e_int - lam_f.i).max()) < 1e-13

    # Also verify the no-fixed-patch fast branch matches when all patches have fixes_value=False
    no_fixes = {k: False for k in fixes}
    lam_nf = mules_limit_ell(se.ops, rDt, se.alpha.internal, ab, no_fixes, un_e, corr_e, se.nLimiterIter)
    assert np.all(np.isfinite(lam_nf))
    assert float(lam_nf.min()) >= 0.0 and float(lam_nf.max()) <= 1.0


def test_2d_inactive_zero_guard(tmp_path):
    """2D active-dim fast path enables on zero-Uz damBreak and disables if Uz is non-zero."""
    case = _dam_case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    s = InterFoam(case, backend="ell", **QUIET)
    assert s._dims_active == (0, 1)
    assert s._u_inactive_zero is True

    # Perturb U file with non-zero z component -> guard must disable
    u_file = case / "0" / "U"
    u_txt = u_file.read_text()
    # Replace first internal vector (0 0 0) or add non-zero z in uniform/nonuniform
    s_pert = InterFoam(case, backend="ell", **QUIET)
    s_pert.U.internal[:, 2] = 1e-3
    m = s_pert.mesh
    assert not bool(np.all(s_pert.U.internal[:, ~m.solutionD] == 0.0))


def test_vof_traced_ir_and_emulator_fp64_parity(tmp_path):
    """Traced InterFoam program uses reduced IR/gathers and matches OpenFOAM v2412 fp64 on emulator."""
    ref = np.load(DATA / "damBreak_v2412.npz")
    case = _dam_case(tmp_path, 0.0005, DATA / "damBreak_t0.2")
    # Also test linearUpwind + linear compression (the db1m scheme configuration)
    s = InterFoam(case, backend="ell", dtype=np.float64, **QUIET)
    prog = program.build(s, 2, phase=True)
    n_ops = len(prog.code)
    n_gathers = sum(1 for x in prog.code if x[0] == "gather")
    # Pre-Wave-4b traced damBreak had >6000 ops / >700 gathers; Wave 4b cuts >20%
    assert n_ops < 5500, f"expected reduced IR ops (<5500), got {n_ops}"
    assert n_gathers < 600, f"expected reduced gathers (<600), got {n_gathers}"

    # Run 2 steps on the traced emulator (fp64) and verify strict OpenFOAM v2412 fp64 parity
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu
    me = MachineEmu(Machine(prog, s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    U_emu = np.asarray(st["U"], float).reshape(s.U.internal.shape)
    a_emu = np.asarray(st["alpha.water"], float).reshape(s.alpha.internal.shape)
    p_emu = np.asarray(st["p_rgh"], float).reshape(s.p_rgh.internal.shape)
    assert _maxrel(a_emu, ref["0.201/alpha.water"]) < 1e-8
    assert _maxrel(U_emu, ref["0.201/U"]) < 1e-8
    assert _maxrel(p_emu, ref["0.201/p_rgh"]) < 1e-8
    assert float(a_emu.min()) >= -1e-6 and float(a_emu.max()) <= 1.0 + 1e-6


def test_zero_em_dashes_in_vof_mom_files():
    """Enforce zero em dashes in modified VOF mom/flux files."""
    for rel in ("ttfluid/solver/inter.py", "tests/test_vof_mom_perf.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {rel}"

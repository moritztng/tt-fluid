"""Parity and regression tests for Wave 2 rhoSimpleFoam, simpleFoam, thermo, and kOmegaSST optimizations."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import program
from ttfluid.resident.machine import Machine
from ttfluid.resident.memu import MachineEmu
from ttfluid.solver import rho_simple, simple, turbulence
from ttfluid.solver.pimple import open_case

ROOT = Path(__file__).resolve().parents[1]
NACA_CASE = ROOT / "tests" / "data" / "aerofoilNACA0012"
PITZ_CASE = ROOT / "cases" / "pitzDaily"


def test_dev2T_matches_reference():
    rng = np.random.default_rng(7)
    g = rng.standard_normal((64, 3, 3))
    T = np.swapaxes(g, -1, -2)
    tr = T[..., 0, 0] + T[..., 1, 1] + T[..., 2, 2]
    ref = T - (2.0 / 3.0) * tr[..., None, None] * np.eye(3, dtype=g.dtype)
    got = simple._dev2T(g)
    assert np.allclose(got, ref, rtol=0, atol=1e-15)


def test_symm_magsqr2_and_gbynu0_match_reference():
    rng = np.random.default_rng(11)
    g = rng.standard_normal((128, 3, 3))
    s = 0.5 * (g + np.swapaxes(g, -1, -2))
    ref_s2 = 2.0 * (s * s).sum(axis=(-1, -2))
    got_s2 = turbulence._symm_magsqr2(g)
    assert np.allclose(got_s2, ref_s2, rtol=1e-14, atol=1e-14)

    tr = (2.0 / 3.0) * (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2])
    d = g + np.swapaxes(g, -1, -2)
    for i in range(3):
        d[..., i, i] = 2.0 * g[..., i, i] - tr
    ref_g0 = (g * d).sum(axis=(-1, -2))
    assert np.allclose(turbulence._gbynu0(g), ref_g0, rtol=1e-14, atol=1e-14)


def test_rho_simple_phase_markers_present():
    s = open_case(NACA_CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None, ell_order="face")
    prog = program.build(s, 1, phase=True)
    seen = {program.PHASES[idx] for idx in prog.phase_at.values()}
    for required in ("mom", "U_solve", "p_asm", "p_solve", "flux", "turb_asm", "turb_solve1", "turb_solve2", "tail"):
        assert required in seen, f"missing phase {required} in {seen}"


def test_rho_simple_explicit_div_kf_matches_matrix_explicit():
    """Traced _explicit_div_kf matches ops.div(phi, Kf).explicit() on aerofoilNACA0012 (fp32 emulator)."""
    s1 = open_case(NACA_CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None, ell_order="face")
    s2 = open_case(NACA_CASE, backend="ell", dtype=np.float32, log=lambda *a, **k: None, ell_order="face")
    # Force s2 to use the original matrix-explicit path
    s2._explicit_div_kf = lambda Kf, K, Kb, scheme, bounded: s2.ops.div(s2.phi, Kf, scheme, bounded=bounded).explicit()

    kw = dict(l1_vec=1, lsplit=2, fuse=True, wplace=2, sliced=True, lsched=True, sched=3, hlate=True, span=2)
    m1 = Machine(program.build(s1, 2, phase=True), s1.mesh, P=4, log=lambda *a, **k: None, **kw)
    m2 = Machine(program.build(s2, 2, phase=True), s2.mesh, P=4, log=lambda *a, **k: None, **kw)
    me1, me2 = MachineEmu(m1), MachineEmu(m2)
    me1.run()
    me2.run()
    st1, st2 = me1.state(), me2.state()
    for field in ("U", "p", "e", "T", "rho", "k", "omega", "nut"):
        v1, v2 = np.asarray(st1[field], np.float64), np.asarray(st2[field], np.float64)
        scale = max(float(np.abs(v2).max()), 1.0)
        rel = float(np.abs(v1 - v2).max()) / scale
        assert rel < 1e-5, f"{field}: rel diff {rel:.3e}"


def test_simple_consistent_reuses_grad_p_and_matches_fp64():
    """pitzDaily SIMPLEC (consistent yes) reuses grad(p) across momentum and pressure assembly with fp64 parity."""
    s_opt = open_case(PITZ_CASE, backend="ell", dtype=np.float64, log=lambda *a, **k: None, ell_order="face")
    s_ref = open_case(PITZ_CASE, backend="ell", dtype=np.float64, log=lambda *a, **k: None, ell_order="face")
    assert s_opt.consistent
    # Disable _last_gp reuse on reference
    orig_solve_mom = s_ref.solve_momentum
    def _no_cache(UEqn, res, name="U"):
        orig_solve_mom(UEqn, res, name=name)
        s_ref._last_gp = None
    s_ref.solve_momentum = _no_cache
    for _ in range(3):
        s_opt.iterate()
        s_ref.iterate()
    for name in ("U", "p"):
        v1 = getattr(s_opt, name).internal
        v2 = getattr(s_ref, name).internal
        assert np.allclose(v1, v2, rtol=1e-13, atol=1e-13), name


def test_momentum_reuses_linear_upwind_grad_and_restores_grad_held():
    """SimpleFoam.momentum() reuses linearUpwind's grad(U) for stress and sub_laplacian, restoring grad_held=None."""
    case = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"
    s = simple.SimpleFoam(str(case), backend="ell", dtype=np.float64, log=lambda *a: None)
    calls = []
    orig_grad = s.ops.grad

    def counting_grad(field, limited=None, **kw):
        if field is s.U:
            calls.append(field.grad_held is not None)
        return orig_grad(field, limited, **kw)

    s.ops.grad = counting_grad
    res = {}
    eq = s.momentum(res)
    assert s.U.grad_held is None
    assert calls[0] is False and all(calls[1:]), f"expected 1 computed grad(U) then cache hits, got {calls}"

    # Verify exact match against reference with grad_held disabled
    s_ref = simple.SimpleFoam(str(case), backend="ell", dtype=np.float64, log=lambda *a: None)
    orig_ref_grad = s_ref.ops.grad
    def uncached_grad(field, limited=None, **kw):
        field.grad_held = None
        return orig_ref_grad(field, limited, **kw)
    s_ref.ops.grad = uncached_grad
    eq_ref = s_ref.momentum({})
    assert np.array_equal(eq.diag, eq_ref.diag)
    assert np.array_equal(eq.source, eq_ref.source)

"""ttfluid.solver.fvc explicit finite-volume operators: grad_held caching bypass/return and vector symmetry-patch
gradient transformation (the two paths changed since v0.1.0)."""
import shutil
from pathlib import Path

import numpy as np

from ttfluid.solver import fields, fvc
from ttfluid.solver.simple import SimpleFoam

DATA = Path(__file__).parent / "data"


def test_grad_held_returned_and_bypassed(pitz):
    """fvc.grad(field) returns field.grad_held verbatim when called without overrides, and recomputes when cell_vals
    is passed explicitly."""
    s = SimpleFoam(pitz, turbulence=False, log=lambda *a, **k: None)
    s.iterate()
    g_ref, gb_ref = fvc.grad(s.U)

    sentinel_g = np.full_like(g_ref, -123.0)
    sentinel_gb = {k: np.full_like(v, -456.0) for k, v in gb_ref.items()}
    s.U.grad_held = (sentinel_g, sentinel_gb)
    try:
        g, gb = fvc.grad(s.U)
        assert g is sentinel_g and gb is sentinel_gb

        g_override, gb_override = fvc.grad(s.U, cell_vals=s.U.internal)
        assert np.allclose(g_override, g_ref, rtol=0, atol=1e-13)
        for k in gb_ref:
            assert np.allclose(gb_override[k], gb_ref[k], rtol=0, atol=1e-13)
    finally:
        s.U.grad_held = None


def test_grad_vector_symmetry_patch(tmp_path):
    """fvc.grad(U) transforms the cell gradient with symmetry_grad on symmetry patches before replacing the normal
    component with snGrad."""
    case = tmp_path / "sym40"
    shutil.copytree(DATA / "sym40", case)
    s = SimpleFoam(case, turbulence=False, backend="face", log=lambda *a, **k: None)
    s.iterate()
    g, gb = fvc.grad(s.U)

    b = s.U.bc["top"]
    p = b.patch
    nf = p.nf
    sn = b.snGrad()
    gi_raw = g[p.faceCells]
    gi_sym = fields.symmetry_grad(p, gi_raw)

    ndg_sym = nf[:, 0, None] * gi_sym[:, 0] + nf[:, 1, None] * gi_sym[:, 1] + nf[:, 2, None] * gi_sym[:, 2]
    expected = gi_sym + nf[:, :, None] * (sn - ndg_sym)[:, None, :]

    ndg_raw = nf[:, 0, None] * gi_raw[:, 0] + nf[:, 1, None] * gi_raw[:, 1] + nf[:, 2, None] * gi_raw[:, 2]
    untransformed = gi_raw + nf[:, :, None] * (sn - ndg_raw)[:, None, :]

    assert np.allclose(gb["top"], expected, rtol=0, atol=1e-14)
    assert np.abs(expected - untransformed).max() > 1e-6

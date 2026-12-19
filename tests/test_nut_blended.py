"""nutUBlendedWallFunction against a line-by-line float64 transcription of OpenFOAM v2412's calcUTau and calcNut
(nutUBlendedWallFunctionFvPatchScalarField.C): the loop leaves after the step whose error falls under 0.001, so that
step's average is taken; a face with uTau 0 never starts."""
# openfoam() is translated from OpenFOAM v2412 nutUBlendedWallFunctionFvPatchScalarField.C (GPL-3.0-or-later,
# Copyright (C) 2016-2022 OpenCFD Ltd), modified in 2026 for TT-Fluid; see THIRD_PARTY_NOTICES.md.
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ttfluid.solver.turbulence import KOmegaSST


def openfoam(nutw, nuw, magGradU, magUp, y, n, kappa=0.41, E=9.8):
    out = []
    for nt, nu, g, u, yy in zip(nutw, nuw, magGradU, magUp, y):
        ut = math.sqrt((nt + nu) * g)
        if abs(ut) > 1e-300:
            error, it = 1e300, 0
            while it < 10 and error > 0.001:
                it += 1
                yPlus = yy * ut / nu
                new = ((u / yPlus) ** n + (kappa * u / math.log(max(E * yPlus, 1 + 1e-4))) ** n) ** (1.0 / n)
                error = abs(ut - new) / (ut + 1e-300)
                ut = 0.5 * (ut + new)
        out.append(max(0.0, ut * ut / (g + 1e-300) - nu))
    return np.array(out)


class _BC:
    def __init__(self, value, snGrad, entry=None):
        self.value, self._g, self.entry = value, snGrad, entry or {}

    def snGrad(self):
        return self._g


@pytest.mark.parametrize("n", [4.0, 2.0])
def test_matches_openfoam_loop(n):
    rng = np.random.default_rng(0)
    m = 64
    nf = np.tile([0.0, 1.0, 0.0], (m, 1))
    Ui = rng.normal(size=(m, 3)) * 10.0
    Ui[0] = 0.0                                   # a face at rest: uTau 0, never starts
    y = rng.uniform(1e-5, 1e-2, m)
    nutw = rng.uniform(0.0, 1e-3, m)
    nutw[0] = 0.0
    g = (Ui - nf * Ui[:, 1:2]) / y[:, None]       # snGrad of a no-slip wall, wall-parallel part
    g[0] = 0.0
    self = SimpleNamespace(kappa=0.41, E=9.8, wd=SimpleNamespace(near={"w": y}), nub=lambda name: np.full(m, 1.5e-5),
                           nut=SimpleNamespace(bc={"w": _BC(nutw, None, {"n": str(n)} if n != 4.0 else {})}),
                           U=SimpleNamespace(bc={"w": _BC(np.zeros((m, 3)), g)}, internal=Ui),
                           mesh=SimpleNamespace(patch={"w": SimpleNamespace(faceCells=np.arange(m), nf=nf)}))
    got = KOmegaSST.nutU_blended(self, "w", nutw)
    magUp = np.linalg.norm(Ui - nf * Ui[:, 1:2], axis=1)
    ref = openfoam(nutw, np.full(m, 1.5e-5), np.linalg.norm(g, axis=1), magUp, y, n)
    assert np.allclose(got, ref, rtol=1e-13, atol=0)

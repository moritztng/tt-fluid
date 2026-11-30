"""A linear solve asked for more than single precision can give (`tolerance 1e-8; relTol 0` on PBiCGStab, a fixed
iteration count) ends at the rounding floor of its system instead of dividing by a dot product that is noise."""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ttfluid.solver import linsolve
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]
QUIET = dict(log=lambda *a, **k: None)


@pytest.fixture
def pitz(tmp_path):
    """pitzDaily with U, k and omega on PBiCGStab at tolerance 0: every solve has to end some other way."""
    case = tmp_path / "pitzDaily"
    shutil.copytree(ROOT / "cases" / "pitzDaily", case)
    f = case / "system" / "fvSolution"
    text, n = re.subn(r'("\(U\|k[^"]*"\s*\{)[^}]*\}', r"\1 solver PBiCGStab; preconditioner DILU; tolerance 0; relTol 0; }",
                      f.read_text())
    assert n == 1
    f.write_text(text)
    return case


def _emulated(case, n=2):
    from ttfluid.resident.emu import Emulator
    from ttfluid.resident.program import build

    s = SimpleFoam(str(case), backend="ell", dtype=np.float32, **QUIET)
    assert s.case.solver_controls("U").tolerance == 0
    return Emulator(build(s, n)).run()


VARIANTS = [("USOLVE", "bicgstab"), ("USOLVE", "bicgstab3"), ("BJOINT", True)]   # pbicgstab, _multi, _joint


@pytest.mark.parametrize("flag,value", VARIANTS)
def test_bicgstab_past_the_floor_stays_finite_on_the_device_program(pitz, monkeypatch, flag, value):
    from ttfluid.resident import krylov

    monkeypatch.setattr(krylov, flag, value)
    h = _emulated(pitz)
    assert len(h) == 2 and all(np.isfinite(v) for row in h for v in row.values()), h
    assert all(row[k] < 100 for row in h for k in ("its0", "its1", "its3", "its4")), h   # U, k, omega: not the 1000 cap


@pytest.mark.parametrize("flag,value", VARIANTS)
def test_bicgstab_past_the_floor_without_the_exit_fails(pitz, monkeypatch, flag, value):
    from ttfluid.resident import krylov

    monkeypatch.setattr(krylov, flag, value)
    monkeypatch.setattr(linsolve, "FLOOR", 0.0)
    h = _emulated(pitz)
    assert not all(np.isfinite(v) for row in h for v in row.values())


def _first_momentum_system(case):
    """Ux of the second iteration from the fp32 host solver: the operator, right-hand side and starting x."""
    s = SimpleFoam(str(case), backend="ell", dtype=np.float32, **QUIET)
    s.iterate()
    inner, got = s.ops.krylov, []

    class Captured(Exception):
        pass

    def krylov(symmetric):
        def run(A, x, b, c):
            got.append((A, x.copy(), np.array(b)))
            raise Captured
        return run

    s.ops.krylov, s.ops.krylov_multi = krylov, None
    with pytest.raises(Captured):
        s.iterate()
    return got[0]


def test_the_floor_exit_is_as_close_to_float64_as_any_tolerance(pitz, monkeypatch):
    """x at the floor exit against the float64 solution of the same matrix, beside the best a hand-picked tolerance
    reaches with the exit off. With the exit off and tolerance 0 the same solve is not finite."""
    import scipy.sparse.linalg as spl

    A, x0, b = _first_momentum_system(pitz)
    exact = spl.spsolve(linsolve.to_csr(A).tocsc(), b.astype(np.float64))

    def error(tolerance):
        x = x0.copy()
        with np.errstate(all="ignore"):
            perf = linsolve.pbicgstab(A, x, b, linsolve.Controls(tolerance=tolerance, relTol=0.0))
        return np.abs(x - exact).max() / np.abs(exact).max(), perf.iterations

    at_floor, its = error(0.0)
    assert its < 200
    monkeypatch.setattr(linsolve, "FLOOR", 0.0)
    by_hand = [error(t)[0] for t in (1e-6, 3e-7, 1e-7, 3e-8, 1e-8)]
    assert at_floor < 1.5 * np.nanmin(by_hand), (at_floor, by_hand)
    assert at_floor < 2e-6
    assert not np.isfinite(error(0.0)[0])

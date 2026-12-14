"""Wave 34: a steady case's smoothSolver runs as the device's Jacobi smoother, so residualControl stops like OpenFOAM."""
import shutil
from pathlib import Path

from ttfluid.cli import smoother_flags

ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"


def _case(tmp_path, edit=None):
    case = Path(shutil.copytree(PITZ, tmp_path / "pitzDaily"))
    if edit:
        f = case / "system" / "fvSolution"
        f.write_text(edit(f.read_text()))
    return case


def test_smoothsolver_maps_to_jacobi_in_steady_simple(tmp_path):
    """pitzDaily as shipped: U and k/omega are smoothSolver, p is GAMG (left to the AMG profile)."""
    assert smoother_flags(_case(tmp_path), "simpleFoam") == ["--usolve", "jacobi3", "--tsolve", "jacobi", "--uomega", "0.9"]


def test_transient_solvers_keep_their_defaults(tmp_path):
    """PISO/PIMPLE and VOF keep BiCGStab: Jacobi's smooth U error misses wall-resolved 3D LES (amg_auto.py)."""
    case = _case(tmp_path)
    for app in ("pimpleFoam", "pisoFoam", "icoFoam", "interFoam"):
        assert smoother_flags(case, app) == []


def test_krylov_entries_are_not_remapped(tmp_path):
    """A U solve named PBiCGStab stays BiCGStab; the turbulence fields still follow their own entry."""
    case = _case(tmp_path, lambda s: s.replace('"(U|k|epsilon|omega|f|v2)"',
                                               'U { solver PBiCGStab; preconditioner DILU; tolerance 1e-5; relTol 0.1; }\n'
                                               '    "(k|epsilon|omega|f|v2)"'))
    assert smoother_flags(case, "simpleFoam") == ["--tsolve", "jacobi", "--uomega", "0.9"]


def test_unreadable_case_gives_no_flags(tmp_path):
    assert smoother_flags(tmp_path / "missing", "simpleFoam") == []


def test_cli_sram_profile_wires_the_smoother():
    """The SRAM profile appends smoother_flags; the DRAM profile (cav1m, naca_1Mb, db1m) is untouched."""
    src = (ROOT / "ttfluid" / "cli.py").read_text()
    assert 'if profile == "sram":\n        base_flags += smoother_flags(case, solver)' in src


def test_ddes1m_gpu_dictionary_matches_the_device_timing_profile():
    """Cell 11 ddes1m: the H100 leg solves to the same tolerances and PIMPLE loop as the timed chip runs."""
    from ttfluid.solver import foamio
    from ttfluid.solver.simple import _lookup
    d = foamio.read_dict(ROOT / "bench" / "nvidia" / "fvSolution.spuma.ddes1m")
    s = d["solvers"]
    first = lambda e, k: float(e[k][0]) if isinstance(e[k], list) else float(e[k])
    p, pf = _lookup(s, "p"), _lookup(s, "pFinal")
    assert p["solver"][0] == "GAMG" and first(p, "tolerance") == 1e-6 and first(p, "relTol") == 0.05
    assert first(pf, "relTol") == 0
    for f in ("U", "UFinal", "nuTilda", "nuTildaFinal"):
        e = _lookup(s, f)
        assert e["solver"][0] == "smoothSolver" and first(e, "tolerance") == 1e-5 and first(e, "relTol") == 0
    pimple = d["PIMPLE"]
    assert (first(pimple, "nOuterCorrectors"), first(pimple, "nCorrectors")) == (1, 2)

"""3D LES conicalDiffuser (WALE, filteredLinear3V, nutUSpaldingWallFunction, backward) vs OpenFOAM v2412."""
from pathlib import Path
import shutil

import numpy as np
import pytest

from ttfluid.solver import supported
from ttfluid.solver.pimple import PimpleFoam
from ttfluid.resident import machine, memu, program

DATA = Path(__file__).parent / "data"
CASE = DATA / "cd_les3d"
REF = DATA / "cd_les3d_v2412.npz"


def _rel(x, ref):
    return float(np.max(np.abs(x - ref)) / max(np.max(np.abs(ref)), 1e-30))


@pytest.mark.parametrize("backend", ["ell", "face"])
def test_conical_diffuser_les_vs_openfoam(backend):
    ref = np.load(REF)
    s = PimpleFoam(CASE, backend=backend)
    for _ in range(5):
        s.step()
    assert _rel(s.U.internal, ref["U"]) < 1e-9
    assert _rel(s.p.internal, ref["p"]) < 1e-9
    assert _rel(s.turb.nut.internal, ref["nut"]) < 1e-9


def test_conical_diffuser_les_failing_arms():
    ref = np.load(REF)
    # 1. WALE turned off (laminar)
    s_lam = PimpleFoam(CASE, backend="ell", turbulence=False)
    for _ in range(5):
        s_lam.step()
    assert _rel(s_lam.p.internal, ref["p"]) > 1e-2

    # 2. Convection scheme swapped away from filteredLinear3V 0.1
    for tokens in (["Gauss", "linear"], ["Gauss", "upwind"], ["Gauss", "filteredLinear3V", "1.0"]):
        s = PimpleFoam(CASE, backend="ell")
        s.case.schemes["divSchemes"]["div(phi,U)"] = tokens
        for _ in range(5):
            s.step()
        assert _rel(s.U.internal, ref["U"]) > 1e-2
        assert _rel(s.p.internal, ref["p"]) > 1e-2

    # 3. nutUSpaldingWallFunction frozen (not updated by nut_patches)
    s_nsp = PimpleFoam(CASE, backend="ell")
    s_nsp.turb.nut_patches = lambda calc: s_nsp.turb.nut.correct_bc()
    for _ in range(5):
        s_nsp.step()
    assert _rel(s_nsp.p.internal, ref["p"]) > 1e-2


def test_filtered_linear3_refusals(tmp_path):
    c = tmp_path / "cd"
    shutil.copytree(CASE, c)
    assert supported.refusals(c, transported=("U",)) == []
    for bad in ("Gauss filteredLinear3V 1.5", "Gauss filteredLinear3V -0.1", "Gauss filteredLinear3V"):
        fvs = (c / "system/fvSchemes").read_text()
        (c / "system/fvSchemes").write_text(
            "\n".join(f"    div(phi,U) {bad};" if "div(phi,U)" in ln else ln for ln in fvs.splitlines()) + "\n"
        )
        r = supported.refusals(c, transported=("U",))
        assert any("div(phi,U)" in k for _, k, _, _ in r), bad


def test_conical_diffuser_les_emulator(tmp_path):
    c = tmp_path / "cd_emu"
    shutil.copytree(CASE, c)
    (c / "system/fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
        "solvers {\n"
        "    p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0; maxIter 500; }\n"
        "    pFinal { $p; }\n"
        "    U { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0; maxIter 500; }\n"
        "    UFinal { $U; }\n"
        "}\n"
        "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n"
    )
    ref = np.load(REF)
    s = PimpleFoam(c, backend="ell", dtype=np.float32)
    prog = program.build(s, 5)
    me = memu.MachineEmu(machine.Machine(prog, s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    U_e = np.asarray(st["U"], float).reshape(ref["U"].shape)
    assert _rel(U_e, ref["U"]) < 1e-3
    assert _rel(np.asarray(st["p"], float), ref["p"]) < 1e-3
    assert _rel(np.asarray(st["nut"], float), ref["nut"]) < 1e-3


def test_amg_pcg_true_residual_restart(tmp_path):
    """amg_pcg with rst > 0 checks true residual b - A x on convergence (and every rst_every iters) and restarts."""
    pytest.importorskip("scipy")
    c = tmp_path / "cd_rst"
    shutil.copytree(CASE, c)
    (c / "system/fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
        "solvers {\n"
        "    p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0; maxIter 500; }\n"
        "    pFinal { $p; }\n"
        "    U { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0; maxIter 500; }\n"
        "    UFinal { $U; }\n"
        "}\n"
        "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n"
    )
    ref = np.load(REF)
    s = PimpleFoam(c, backend="ell", dtype=np.float32)
    owner = machine.rcb(np.asarray(s.mesh.C), 16)
    shape = dict(agg=3, fine="sym", k=2, a=8, coarse="sym", ck=2, ca=8, kc=8, ac=30, w=1.0, rst=5, rst_every=20)
    prog = program.build(s, 5, amg_owner=owner, amg_kind="matched", amg_vshape=shape)
    me = memu.MachineEmu(machine.Machine(prog, s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    U_e = np.asarray(st["U"], float).reshape(ref["U"].shape)
    assert _rel(U_e, ref["U"]) < 1e-3
    assert _rel(np.asarray(st["p"], float), ref["p"]) < 1e-3
    assert _rel(np.asarray(st["nut"], float), ref["nut"]) < 1e-3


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


def test_amg_matched_part_chip_anisotropic():
    """part=chip aggregates across cores inside a chip (never across chips) and cuts PCG iterations on anisotropic meshes."""
    pytest.importorskip("scipy")
    from ttfluid.resident import amg

    nx, ny, nz = 16, 16, 24
    dz = (1.35 ** np.arange(nz))[::-1]
    dz = dz / dz.sum()
    dx = np.full(nx, 1.0 / nx)
    dy = np.full(ny, 1.0 / ny)
    xc, yc, zc = np.cumsum(dx) - 0.5 * dx, np.cumsum(dy) - 0.5 * dy, np.cumsum(dz) - 0.5 * dz
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    C = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    n = nx * ny * nz
    idx = np.arange(n, dtype=np.int64).reshape(nx, ny, nz)
    DX, DY, DZ = np.meshgrid(dx, dy, dz, indexing="ij")
    nbr = np.repeat(np.arange(n, dtype=np.int64)[:, None], 6, axis=1)
    mask = np.zeros((n, 6), bool)
    w = np.zeros((n, 6), np.float64)
    for ax, (s0, s1) in enumerate([(0, 1), (2, 3), (4, 5)]):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax], sl1[ax] = slice(None, -1), slice(1, None)
        a, b = idx[tuple(sl0)].ravel(), idx[tuple(sl1)].ravel()
        if ax == 0:
            wf = (DY[tuple(sl0)] * DZ[tuple(sl0)] / (0.5 * (DX[tuple(sl0)] + DX[tuple(sl1)]))).ravel()
        elif ax == 1:
            wf = (DX[tuple(sl0)] * DZ[tuple(sl0)] / (0.5 * (DY[tuple(sl0)] + DY[tuple(sl1)]))).ravel()
        else:
            wf = (DX[tuple(sl0)] * DY[tuple(sl0)] / (0.5 * (DZ[tuple(sl0)] + DZ[tuple(sl1)]))).ravel()
        nbr[a, s0] = b; mask[a, s0] = True; w[a, s0] = wf
        nbr[b, s1] = a; mask[b, s1] = True; w[b, s1] = wf
    d = w.sum(axis=1).copy()
    d[idx[:, :, 0].ravel()] += (DX[:, :, 0] * DY[:, :, 0] / (0.5 * DZ[:, :, 0])).ravel()
    off = -w
    x_true = 0.5 * X.ravel() + 0.1 * np.sin(2.0 * np.pi * Y.ravel()) * np.cos(np.pi * Z.ravel())
    b = d * x_true + (off * x_true[nbr]).sum(axis=1)

    P, chip_cores = 16, 8
    owner = machine.rcb(C, P)
    shape_base = dict(fine="add", k=1, a=4, coarse="sym", ck=1, ca=4, kc=8, ac=30, w=1.35)

    def solve_its(part_arr, mc):
        aggs = amg.matched(nbr, mask, w, part_arr, passes=2, max_coarse=mc)
        levels = amg.build(nbr, mask, aggs, w, shape=shape_base, owner=owner, chip_cores=chip_cores)
        ops = amg.Ops(levels, d, off, nbr, dtype=np.float64, shape=shape_base)
        x = np.zeros(n)
        r = b.copy()
        nf = float(np.abs(b).sum() + 1e-20)
        p_vec = np.zeros(n)
        rho_old = 1.0
        for it in range(1, 301):
            z = ops.vcycle(r)
            rho = float(np.dot(r, z))
            p_vec = z if it == 1 else z + (rho / rho_old) * p_vec
            q = ops.spmv(0, p_vec)
            alpha = rho / float(np.dot(p_vec, q))
            x += alpha * p_vec
            r -= alpha * q
            rho_old = rho
            if float(np.abs(r).sum() / nf) < 1e-5:
                return it, levels
        return 300, levels

    its_core, lev_core = solve_its(owner, 18 * P)
    its_chip, lev_chip = solve_its(owner // chip_cores, 64)
    assert its_chip * 2 <= its_core, f"expected >=2x fewer its with part=chip: core={its_core} chip={its_chip}"
    assert lev_chip[-1].nc < lev_core[-1].nc
    # Verify no aggregate in lev_chip[0] spans two chips
    chip0 = owner // chip_cores
    m = lev_chip[0].M
    mw = lev_chip[0].Mw > 0
    for j in range(1, m.shape[1]):
        live = mw[:, j]
        assert np.all(chip0[m[live, j]] == chip0[m[live, 0]])


def test_amg_matched_part_chip_emulator(tmp_path):
    """program.build with part=chip and mc=64 lowers cleanly on 2 chips and matches OpenFOAM v2412."""
    pytest.importorskip("scipy")
    c = tmp_path / "cd_chip"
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
    shape = dict(agg=3, part="chip", mc=64, fine="add", k=1, a=4, coarse="sym", ck=1, ca=4, kc=8, ac=30, w=1.35)
    prog = program.build(s, 5, amg_owner=owner, amg_kind="matched", amg_chip_cores=8, amg_vshape=shape)
    me = memu.MachineEmu(machine.Machine(prog, s.mesh, 16, log=lambda *a: None))
    me.run()
    st = me.state()
    U_e = np.asarray(st["U"], float).reshape(ref["U"].shape)
    assert _rel(U_e, ref["U"]) < 1e-3
    assert _rel(np.asarray(st["p"], float), ref["p"]) < 1e-3
    assert _rel(np.asarray(st["nut"], float), ref["nut"]) < 1e-3
    # Failing arm: invalid part value must raise ValueError
    s_bad = PimpleFoam(c, backend="ell", dtype=np.float32)
    with pytest.raises(ValueError, match="amg_shape part="):
        program.build(s_bad, 1, amg_owner=owner, amg_kind="matched", amg_vshape=dict(shape, part="bogus"))


def test_amg_matched_part_chip_halo_slots():
    """Deep part=chip hierarchy with unstacked (C=1) coarse slots stays well under NH=32 halo slots."""
    pytest.importorskip("scipy")
    from ttfluid.resident import sa
    s = PimpleFoam(CASE, backend="ell", dtype=np.float32)
    P = 110
    owner = machine.rcb(np.asarray(s.mesh.C), P)
    shape = dict(agg=2, part="chip", mc=4, fine="add", k=1, a=4, coarse="sym", ck=1, ca=4, kc=8, ac=30, w=1.35)
    old_chunk = sa.CHUNK
    sa.CHUNK = 0.001
    try:
        prog = program.build(s, 2, amg_owner=owner, amg_kind="matched", amg_stack=True, amg_chip_cores=P, amg_vshape=shape)
    finally:
        sa.CHUNK = old_chunk
    m = machine.Machine(prog, s.mesh, P, layout="rcb", tiles=1, chip_cores=P, hlate=True, gbatch=True, fuse=True, lsched=True, log=lambda *a: None)
    assert m.nhalo <= 10, f"expected <=10 halo slots for 5 coarse levels, got {m.nhalo}"



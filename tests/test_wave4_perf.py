"""Unit and regression tests for G4 Wave-4 Blackhole performance optimizations."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import amg, krylov
from ttfluid.resident.machine import mesh_faces, rcb
from ttfluid.resident.emu import Emulator
from ttfluid.resident.program import amg_setup, build
from ttfluid.resident.trace import Space, Tracer
from ttfluid.solver.inter import InterFoam
from ttfluid.solver.pimple import PimpleFoam
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"
CAVITY = ROOT / "cases" / "cavity"
DAMBREAK = ROOT / "cases" / "damBreak"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def test_amg1_single_tile_autostack():
    """amg.attach() auto-stacks l == 0 when the stacked space fits in one 1024-lane tile per core,
    and leaves multi-tile l == 0 unstacked unless stack=True is explicitly requested."""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    faces = mesh_faces(sf.mesh)

    # 110 cores (Blackhole): amg1 has ~17 rows/core * 9 slots <= 1024 -> auto-stacked.
    owner_bh = rcb(sf.mesh.C, 110, faces=faces)
    levels_bh = amg_setup(sf.ops, owner_bh, log=lambda *x: None, kind="matched", shape=VSHAPE)
    tr_bh = Tracer(np.float32)
    amg.attach(tr_bh, levels_bh, Space("cells", len(sf.mesh.C)), stack=False, owner=owner_bh)
    assert levels_bh[0].gchunks is not None
    assert levels_bh[0].mchunks is not None

    # 8 cores: amg1 has ~240 rows/core * 9 slots > 1024 -> gchunks stays unstacked unless stack=True.
    owner_8 = rcb(sf.mesh.C, 8, faces=faces)
    levels_8 = amg_setup(sf.ops, owner_8, log=lambda *x: None, kind="matched", shape=VSHAPE)
    tr_8 = Tracer(np.float32)
    amg.attach(tr_8, levels_8, Space("cells", len(sf.mesh.C)), stack=False, owner=owner_8)
    assert levels_8[0].gchunks is None

    levels_8_forced = amg_setup(sf.ops, owner_8, log=lambda *x: None, kind="matched", shape=VSHAPE)
    tr_8f = Tracer(np.float32)
    amg.attach(tr_8f, levels_8_forced, Space("cells", len(sf.mesh.C)), stack=True, owner=owner_8)
    assert levels_8_forced[0].gchunks is not None


def _count_amg_ops_builds(monkeypatch, solver_cls, case_dir, steps):
    orig_cycle = krylov.cycle
    orig_amg_ops = amg.Ops
    calls = {"cycle": 0, "ops_init": 0}

    def counted_cycle(A, levels):
        calls["cycle"] += 1
        return orig_cycle(A, levels)

    class CountedOps(orig_amg_ops):
        def __init__(self, *args, **kwargs):
            calls["ops_init"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(krylov, "cycle", counted_cycle)
    monkeypatch.setattr(amg, "Ops", CountedOps)
    sf = solver_cls(str(case_dir), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 4, faces=mesh_faces(sf.mesh))
    prog = build(sf, steps, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=4)
    return prog, calls


def test_galerkin_ssa_cache_reuses_coarse_ops_and_bit_exact(monkeypatch):
    """Exact Galerkin SSA cache in krylov.cycle reuses coarse operators across PISO correctors
    in both icoFoam/PimpleFoam (2 correctors) and interFoam (3 correctors) with bit-exact parity."""
    base_cycle = krylov.cycle
    for solver_cls, case_dir, n_corr, steps in [
        (PimpleFoam, CAVITY, 2, 3),
        (InterFoam, DAMBREAK, 3, 2),
    ]:
        monkeypatch.setattr(krylov, "cycle", base_cycle)
        prog_cached, calls = _count_amg_ops_builds(monkeypatch, solver_cls, case_dir, steps)
        assert calls["cycle"] == n_corr
        assert calls["ops_init"] == 1

        # Compare against uncached build: must be bit-exact on all output fields.
        orig_cycle = krylov.cycle

        def uncached_cycle(A, levels):
            if hasattr(A.d.tr, "_amg_ops_cache"):
                A.d.tr._amg_ops_cache.clear()
            return orig_cycle(A, levels)

        monkeypatch.setattr(krylov, "cycle", uncached_cycle)
        sf_ref = solver_cls(str(case_dir), backend="ell", dtype=np.float32, log=lambda *x: None)
        owner = rcb(sf_ref.mesh.C, 4, faces=mesh_faces(sf_ref.mesh))
        prog_uncached = build(sf_ref, steps, amg_owner=owner, amg_kind="matched", amg_stack=False,
                              amg_vshape=VSHAPE, amg_min_core=4)

        def _run_emu(prog):
            em = Emulator(prog)
            # Machine hoists immediates to the prologue; mirror that for Emulator when a loop is skipped.
            for ins in prog.code:
                if ins[0] == "imm":
                    em.regs[ins[1]] = prog.dtype.type(ins[2])
            return em, em.run()

        em_c, hist_c = _run_emu(prog_cached)
        em_u, hist_u = _run_emu(prog_uncached)
        assert hist_c == hist_u
        st_c = em_c.state()
        st_u = em_u.state()
        assert set(st_c.keys()) == set(st_u.keys())
        for k in st_c:
            np.testing.assert_array_equal(st_c[k], st_u[k], err_msg=f"{case_dir.name} field {k} mismatch")


def test_run_mesh_tabdense_auto_default():
    """run_mesh.py auto-enables --tabdense 530 on Blackhole with --tabstream unless explicitly 0 or wide."""
    src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "\"--tabdense\", type=int, default=None" in src
    assert "a.tabdense = 250 if (a.arch in (\"bh\", \"bh12\") and a.tabstream and not a.wide) else 0" in src
    assert "LOWER[\"tabdense\"] = a.tabdense" in src

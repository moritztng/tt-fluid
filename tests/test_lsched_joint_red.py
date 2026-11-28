"""Verify _lsched(keep_reds=True) + 3-way _adjacent_reduces never splits 2-3 way joint reductions
across SpMV gathers in BiCGStab (--bjoint 1, bit-exact) or Chronopoulos-Gear PCG (--cg1 1, 1 red/it),
on both single-stage (red2=False) and two-stage 8-chip (red2=True) meshes."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pitz(cg1=False, bjoint=True, n=1):
    from ttfluid.resident import krylov
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    old = (krylov.CG1, krylov.JOINT, krylov.BJOINT)
    try:
        krylov.CG1, krylov.JOINT, krylov.BJOINT = cg1, True, bjoint
        s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                       log=lambda *a: None, ell_order="face")
        return s.mesh, build(s, n, phase=True)
    finally:
        krylov.CG1, krylov.JOINT, krylov.BJOINT = old


def _phase_reds(m, prog):
    from ttfluid.resident.program import PHASES
    pa = prog.phase_at
    ph, out = "top", {}
    for ins in m.mir:
        if ins[0] == "label" and ins[1] in pa:
            ph = PHASES[pa[ins[1]]]
        if ins[0] in ("red", "red2"):
            n = (len(ins) - (2 if len(ins) % 2 == 0 else 1)) // 2 if ins[0] == "red2" else 1
            out.setdefault(ph, []).append((ins[0], n))
    return out


def test_lsched_preserves_3way_bjoint_and_cg1_bitexact():
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.memu import MachineEmu

    kw = dict(layout="rcb", tiles=4, chip_cores=2, chip_line=True, l1_vec=4, fuse=True,
              redm=True, wplace=2, sliced=True, cse_ir=4, hlate=True, pseg=4, span=3,
              span_homes=True, lsplit=2, gbatch=True, tmask=1, log=lambda *a: None)

    for cg1 in (False, True):
        mesh, prog = _pitz(cg1=cg1, bjoint=True)
        m0 = Machine(prog, mesh, 4, lsched=False, **kw)
        m1 = Machine(prog, mesh, 4, lsched=True, **kw)
        r1 = _phase_reds(m1, prog)
        # BiCGStab (--bjoint 1) must keep its 3-way (|s|, t.t, t.s) reduction intact under --lsched
        for ph in ("U_solve", "k_solve", "omega_solve"):
            assert any(k == "red2" and n == 3 for k, n in r1[ph]), (cg1, ph, r1[ph])
        e0, e1 = MachineEmu(m0), MachineEmu(m1)
        e0.run()
        e1.run()
        s0, s1 = e0.state(), e1.state()
        for k in s0:
            assert np.array_equal(s0[k].view(np.uint32), s1[k].view(np.uint32)), (cg1, k)
        if cg1:
            # Chronopoulos-Gear PCG: 1 reduction per iteration (only 1 setup red + 1 red2/it)
            assert e1.phtiles["p_solve"]["red"] <= 1, e1.phtiles["p_solve"]
            assert e1.phtiles["p_solve"]["red2"] >= 10, e1.phtiles["p_solve"]


def test_cg1_red2_8chip_devsim():
    from ttfluid.resident import encode as E
    from ttfluid.resident.devsim import DevSim
    from ttfluid.resident.machine import Machine, _red2_split
    from ttfluid.resident.memu import MachineEmu

    mesh, prog = _pitz(cg1=True, bjoint=True)
    m = Machine(prog, mesh, 32, layout="rcb", tiles=4, chip_cores=4, red2=True, chip_line=True,
                l1_vec=8, fuse=True, redm=True, wplace=2, lsched=True, sliced=True, cse_ir=4,
                hlate=True, pseg=4, span=3, span_homes=True, lsplit=2, gbatch=True, tmask=1,
                log=lambda *a: None)
    assert m.red2 and m.joint_red
    # Both scope=1 and scope=2 must carry 3-way joint reductions (p_solve CG1 + BiCGStab)
    s3 = {_red2_split(ins)[2] for ins in m.mir if ins[0] == "red2" and len(_red2_split(ins)[0]) == 3}
    assert s3 == {1, 2}, s3

    em = MachineEmu(m)
    em.run()
    # Two-stage red2 counts 2 red2 ops (scope 1 + scope 2) per logical CG1 reduction; lone reds <= 2 (setup only)
    assert em.phtiles["p_solve"]["red"] <= 2, em.phtiles["p_solve"]
    assert em.phtiles["p_solve"]["red2"] >= 20, em.phtiles["p_solve"]

    enc = E.Encoded(m, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=1, arena=False)
    res = DevSim(enc, em.branches, depth=1).run()
    assert res["reductions"] > 0

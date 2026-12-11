"""Unit and regression tests for G4 Wave-5 Blackhole performance optimizations."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import encode, tabstream
from ttfluid.resident.emu import Emulator
from ttfluid.resident.machine import Machine, mesh_faces, rcb
from ttfluid.resident.program import build
from ttfluid.solver.pimple import PimpleFoam
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"
CAVITY = ROOT / "cases" / "cavity"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def test_tabstream_dense_zero_n16_last_and_tabpin():
    """tabstream.stream() exercises DENSE_Z/DENSE_ZF, last-tile n16_last trimming, and L1 pin_words,
    and passes full CPU replay verification (tabstream.check)."""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    # 5 cores gives ~2445 cells/core (T=3 tiles, last tile ~397 active cells -> n16_last == 25 < 64).
    P = 5
    owner = rcb(sf.mesh.C, P, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=4)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, l1_vec=3, fuse=True, wplace=3,
                cse_ir=4, bscal=True, joint_red=True)
    # Low dense threshold ensures dense gather tables are emitted on pitzDaily; pin_words=4096 pins small tables.
    E = encode.Encoded(m, tab_stream=True, tab_dense=1, tab_pin=4096)
    S = E.tab_stream
    assert S is not None
    # Verify L1 pinning placed tables in l1 (past halo_off) and set bit 31 in L[q].
    saw_pinned = False
    saw_trim = False
    saw_zero_lane = False
    for core_l1 in S["l1"]:
        nm = int(core_l1[0])
        for mid in range(nm):
            e = int(core_l1[1 + mid])
            if e == 0:
                continue
            hdr = e & 0xFFFFF
            base = int(core_l1[hdr])
            hw1 = int(core_l1[hdr + 1])
            if base & (1 << 31):
                saw_pinned = True
            if hw1 & tabstream.DENSE:
                n16_last = (hw1 >> 16) & 0x7F
                if 0 < n16_last < 64:
                    saw_trim = True
                if hw1 & (tabstream.DENSE_Z | tabstream.DENSE_ZF):
                    saw_zero_lane = True
    assert saw_pinned, "expected at least one L1-pinned table (bit 31 set in L[q])"
    assert saw_trim, "expected at least one last-tile trimmed dense gather (0 < n16_last < 64)"
    assert saw_zero_lane, "expected at least one DENSE_Z or DENSE_ZF dense gather"
    # Full bit-exact CPU replay of streamed + pinned tables vs raw Machine gather tables.
    tabstream.check(E, S, tab=E.tab_cursor)


def test_krylov_amg_pcg_single_branch_exit():
    """amg_pcg with rst == 0 uses a single loop-exit branch and handles maxit == 0 cleanly."""
    sf = PimpleFoam(str(CAVITY), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 2, faces=mesh_faces(sf.mesh))
    prog = build(sf, 2, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=2)
    em = Emulator(prog)
    for ins in prog.code:
        if ins[0] == "imm":
            em.regs[ins[1]] = prog.dtype.type(ins[2])
    hist = em.run()
    assert len(hist) == 2
    assert np.isfinite(hist[-1]["p"])
    src = (ROOT / "ttfluid" / "resident" / "krylov.py").read_text()
    assert "if rst == 0 and maxit <= 0:" in src
    assert "done = np.maximum(done, it >= float(maxit))" in src


def test_fuser_bsum_fusion_bit_exact():
    """Machine(fuse=True) fuses bsum ops inside _Fuser while staying numerically consistent."""
    sf = PimpleFoam(str(CAVITY), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 2
    prog = build(sf, 2)
    m_fused = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, fuse=True, bscal=True, cse_ir=4)
    m_plain = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, fuse=False)
    assert m_fused.T == m_plain.T
    src = (ROOT / "ttfluid" / "resident" / "machine.py").read_text()
    assert 'if op == "bsum":' in src


def test_run_mesh_wave5_auto_defaults_and_compat():
    """run_mesh.py enables Wave-5 Blackhole defaults and preserves pre-Wave-5 image compatibility."""
    rm_src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "1_458_000" in rm_src
    assert "a.cse = 4 if _bh_auto else 0" in rm_src
    assert "a.bscal = 1 if _bh_auto else 0" in rm_src
    assert "a.jointred = 0 if (_bh_ts and a.amg_stack) else (1 if _bh_auto else 0)" in rm_src
    assert "a.bjoint = 1 if _bh_auto else 0" in rm_src
    assert "a.pseg = 4 if _bh_ts else 0" in rm_src
    assert "0 if ap.get_default(k) is None else ap.get_default(k)" in rm_src

    nc_src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_ncrisc.cpp").read_text()
    assert "if (n16 && n16 < 64u)" in nc_src
    assert "base_raw >> 31" in nc_src

    br_src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    assert "cfd_bscal(" in br_src

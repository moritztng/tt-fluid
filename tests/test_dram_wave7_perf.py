"""Regression tests for Gate G4 Wave 16b (flx2-perf-dram-wave7)."""
from pathlib import Path

import numpy as np

from ttfluid.resident import encode, machine
from ttfluid.resident.program import build
from ttfluid.solver.pimple import open_case

ROOT = Path(__file__).resolve().parents[1]
PITZ = ROOT / "cases" / "pitzDaily"


def test_enc_analysis_cache_invalidated_across_machine_place():
    """Machine.place() rewrites MIR/phys/hpages/cpages on --l1 auto DRAM retries.
    Encoded._enc_analysis_cache must not return stale deadpass/kfold tables from
    the pre-place() all-L1 layout."""
    s = open_case(PITZ, backend="ell", dtype=np.float32, log=lambda *a: None)
    prog = build(s, 2, amg_owner=np.zeros(s.mesh.nCells, np.int32),
                 amg_kind="matched", phase=True, reuse_gu=True)

    # Path A: start with all-L1, encode once (populates _enc_analysis_cache),
    # then re-place to l1_vec=1 (exactly what run_mesh --l1 auto does) and encode again.
    m_auto = machine.Machine(
        prog, s.mesh, P=2, layout="rcb", fuse=True, lsched=True,
        wplace=3, span=3, sched=3, dedup=2, pseg=4,
        joint_red=True, bscal=True, deadpass=True, kfold=True, log=lambda *a: None,
    )
    _ = encode.Encoded(m_auto, page=True, pdev=2, tab_stream=True, tab_sort=True, workers=1)
    m_auto.place(1)
    e_auto = encode.Encoded(m_auto, page=True, pdev=2, tab_stream=True, tab_sort=True, workers=1)

    # Path B: fresh Machine directly placed at l1_vec=1.
    m_ref = machine.Machine(
        prog, s.mesh, P=2, layout="rcb", fuse=True, lsched=True,
        l1_vec=1, wplace=3, span=3, sched=3, dedup=2, pseg=4,
        joint_red=True, bscal=True, deadpass=True, kfold=True, log=lambda *a: None,
    )
    e_ref = encode.Encoded(m_ref, page=True, pdev=2, tab_stream=True, tab_sort=True, workers=1)

    assert e_auto.dp_map == e_ref.dp_map
    np.testing.assert_array_equal(e_auto.dp, e_ref.dp)
    np.testing.assert_array_equal(e_auto.kfold, e_ref.kfold)
    assert e_auto.kfold_regs == e_ref.kfold_regs


def test_matched_amg_lag_builds_and_encodes():
    """--amg-lag > 1 must work for matched AMG (including chunked Stacked operators)."""
    s = open_case(PITZ, backend="ell", dtype=np.float32, log=lambda *a: None)
    prog = build(s, 5, amg_owner=np.zeros(s.mesh.nCells, np.int32),
                 amg_kind="matched", amg_lag=4, amg_lag_warm=2, reuse_gu=True)
    m = machine.Machine(
        prog, s.mesh, P=2, layout="rcb", fuse=True, lsched=True,
        l1_vec=1, wplace=3, span=3, sched=3, dedup=2, pseg=4,
        joint_red=True, bscal=True, deadpass=True, kfold=True, log=lambda *a: None,
    )
    e = encode.Encoded(m, page=True, pdev=2, tab_stream=True, tab_sort=True, workers=1)
    assert len(e.c) > 0 and len(e.b) > 0 and len(e.n) > 0


def test_kernel_glog_and_wide_bwin_present():
    """Verify CFD_GLOG=128 dirty log and CFD_WIDE BWIN=2048 wiring exist in kernels & run_mesh."""
    brisc = (ROOT / "ttfluid/device/kernels/vm_brisc.cpp").read_text()
    ncrisc = (ROOT / "ttfluid/device/kernels/vm_ncrisc.cpp").read_text()
    rm = (ROOT / "ttfluid/device/run_mesh.py").read_text()
    assert "CFD_GLOG" in brisc and "GLOG_N" in brisc
    assert "CFD_GLOG" in ncrisc and "GLOG_N" in ncrisc
    assert "CFD_GLOG" in rm and "2048" in rm

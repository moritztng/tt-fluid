"""Unit and regression tests for G4 Wave-6 Blackhole performance optimizations."""
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import encode, tabstream
from ttfluid.resident.machine import Machine, mesh_faces, rcb
from ttfluid.resident.program import build
from ttfluid.solver.pimple import PimpleFoam
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
PITZ = ROOT / "cases" / "pitzDaily"
CAVITY = ROOT / "cases" / "cavity"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def test_tabstream_depth_first_pinning_and_n16_last_live_lanes():
    """Wave-6 tabstream uses depth-first map weighting and preserves live lanes under n16_last."""
    sf = SimpleFoam(str(PITZ), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 5
    owner = rcb(sf.mesh.C, P, faces=mesh_faces(sf.mesh))
    prog = build(sf, 1, amg_owner=owner, amg_kind="matched", amg_stack=False, amg_vshape=VSHAPE, amg_min_core=4)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, l1_vec=3, fuse=True, wplace=3,
                cse_ir=4, bscal=True, joint_red=True)
    E = encode.Encoded(m, tab_stream=True, tab_dense=250, tab_pin=4096)
    S = E.tab_stream
    assert S is not None
    # Verify _map_weights returns both per-map weights and max loop depths with depth >= 1 present.
    n_maps = int(S["l1"][0][0])
    map_w, map_d = tabstream._map_weights(E, n_maps, False)
    assert len(map_w) == n_maps and len(map_d) == n_maps
    assert max(map_d) >= 1, "expected at least one gather map inside a loop (depth >= 1)"
    # Full bit-exact CPU replay of streamed + pinned + dense-trimmed tables.
    tabstream.check(E, S, tab=E.tab_cursor)


def test_single_tile_machine_pins_depth_ge_1_consts():
    """On T == 1 machines, Wave-6 keeps depth >= 1 loop constants resident in L1 to eliminate B_FETCH."""
    sf = PimpleFoam(str(CAVITY), backend="ell", dtype=np.float32, log=lambda *x: None)
    P = 2
    prog = build(sf, 2)
    m = Machine(prog, sf.mesh, P, layout="rcb", chip_cores=P, fuse=True, bscal=True, cse_ir=4)
    assert m.T == 1
    assert sum(1 for ins in m.mir if ins[0] == "fetch") == 0
    src = (ROOT / "ttfluid" / "resident" / "machine.py").read_text()
    assert "if self.T == 1:" in src
    assert "budget = max(0, 120 - sum(self.size(r) for r in resident))" in src


def test_run_mesh_wave6_bh_defaults_and_low_l1_gcache():
    """run_mesh.py enables Wave-6 Blackhole defaults and keeps gcache on low-L1 tabstream builds."""
    rm_src = (ROOT / "ttfluid" / "device" / "run_mesh.py").read_text()
    assert "1_458_000" in rm_src
    assert "a.bjoint = 1 if _bh_auto else 0" in rm_src
    assert "a.dedup = 2 if _bh_ts else 0" in rm_src
    assert "a.gbatch = 1 if _bh_ts else 0" in rm_src
    assert "a.tabdense = 250 if (a.arch in (\"bh\", \"bh12\") and a.tabstream and not a.wide) else 0" in rm_src
    assert "100_000" in rm_src
    assert "os._exit(0)" in rm_src
    # Low-L1 explicit builds (e.g. --l1 3) must keep gcache enabled.
    assert "int(a.l1) >= 12" in rm_src


def test_wave6_kernel_fastpaths():
    """Wave-6 device kernels include SFPU div/min/max, unified dense mailbox, batched N_CODE, and xy_tab."""
    comp_src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_compute.cpp").read_text()
    assert "cfd_sfpu_div(" in comp_src
    # min and max share one SFPSWAP replay that stores the max or the min lane
    assert "SFPSWAP_MOD1_VEC_MIN_MAX" in comp_src
    assert "cfd_sfpu_minmax_fast(b, c, a, true)" in comp_src
    assert "cfd_sfpu_minmax_fast(b, c, a, false)" in comp_src

    nc_src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_ncrisc.cpp").read_text()
    assert "D_SRC = DMB" in nc_src
    assert "case N_CODE:" in nc_src
    assert "dense_tile" in nc_src

    br_src = (ROOT / "ttfluid" / "device" / "kernels" / "vm_brisc.cpp").read_text()
    assert "uint32_t xy_tab[128];" in br_src
    assert "get_xy" in br_src

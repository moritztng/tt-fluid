"""--phase-levels: the multigrid cycle's coarse levels become phases p_l1.. without changing what is computed."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident.machine import mesh_faces, rcb
from ttfluid.resident.program import PHASES, build
from ttfluid.solver.simple import SimpleFoam

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "cases" / "pitzDaily"
SHAPE = "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35"
VSHAPE = dict(agg=4, fine="add", k=1, a=4.0, coarse="sym", ck=1, ca=4.0, kc=4, ac=30.0, w=1.35)


def _prog(phase):
    sf = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *x: None)
    owner = rcb(sf.mesh.C, 8, faces=mesh_faces(sf.mesh))
    return build(sf, 3, amg_owner=owner, amg_kind="matched", amg_stack=True, amg_vshape=VSHAPE, amg_min_core=8, phase=phase)


def test_level_markers_nest_and_leave_the_code_alone():
    plain, lev = _prog(True), _prog(2)
    ids = lambda p: [p.phase_at[i[1]] for i in p.code if i[0] == "label" and i[1] in p.phase_at]
    p, l1 = PHASES.index("p_solve"), PHASES.index("p_l1")
    assert max(ids(plain)) < l1                      # the arm that fails if the markers were always on
    seq = ids(lev)
    assert [x for x in seq if x < l1 and x != p] == [x for x in ids(plain) if x != p]   # the SIMPLE phases stay put
    cyc = seq[seq.index(l1):]
    cyc = cyc[:cyc.index(p) + 1]                     # one cycle: down to the last level and back up to the fine one
    depth = max(cyc) - l1 + 1
    down = list(range(l1, l1 + depth))
    assert depth >= 2 and cyc == down + down[-2::-1] + [p]
    ops = lambda q: [i[0] for i in q.code if i[0] != "label"]
    assert ops(plain) == ops(lev)


def test_phase_levels_emulates_to_the_solver():
    cmd = [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3", "--case", str(CASE), "--arch", "bh", "--cores", "4",
           "--mesh", "2,2", "--block2d", "--layout", "rcb", "--gw", "1", "--nsh", "1", "--fuse", "--sliced", "--lsched",
           "--hlate", "1", "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-global", "--amg-min-core", "8",
           "--amg-shape", SHAPE, "--phase-levels", "--emuonly", "--emu-check"]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

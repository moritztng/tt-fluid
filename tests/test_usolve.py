"""Unit tests and broken arms for coupled multi-RHS U/k/omega solves (--usolve, --tsolve, --ucad)."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from ttfluid.resident import krylov, program
from ttfluid.resident.devsim import DevSim
from ttfluid.resident.encode import Encoded
from ttfluid.resident.machine import Machine
from ttfluid.resident.memu import MachineEmu
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "pitzDaily"
STACK4_KW = dict(
    l1_vec=3, lsplit=2, fuse=True, wplace=2, sliced=True, lsched=True,
    sched=3, hlate=True, span=3, pseg=4, cse_ir=4, gbatch=True, dedup=True,
)


def _digest(me):
    h = hashlib.sha256()
    for name, val in sorted(me.state().items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(val, np.float32).tobytes())
    return h.hexdigest()[:16]


def _run(usolve="bicgstab", tsolve="bicgstab", ucad=1, uomega=1.0, ubreak=False, n=3, devsim=False):
    saved = (krylov.USOLVE, krylov.TSOLVE, krylov.UCAD, krylov.UOMEGA, krylov.UBREAK)
    try:
        krylov.USOLVE = usolve
        krylov.TSOLVE = tsolve
        krylov.UCAD = ucad
        krylov.UOMEGA = uomega
        krylov.UBREAK = ubreak
        s = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
        prog = program.build(s, n, phase=True)
        m = Machine(prog, s.mesh, P=2, log=lambda *a: None, **STACK4_KW)
        me = MachineEmu(m)
        rows = me.run()
        dig = _digest(me)
        if devsim:
            E = Encoded(m, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=1)
            r = DevSim(E, me.branches).run()
            assert r is not None
        return m, rows, dig
    finally:
        krylov.USOLVE, krylov.TSOLVE, krylov.UCAD, krylov.UOMEGA, krylov.UBREAK = saved


def test_bicgstab3_bitwise_and_broken_arm():
    """Coupled 3-RHS BiCGStab is bitwise identical to sequential BiCGStab under Stack 4; broken arm diverges."""
    _, r0, d0 = _run("bicgstab", "bicgstab", n=2)
    m3, r3, d3 = _run("bicgstab3", "bicgstab", n=2, devsim=True)
    assert d3 == d0, f"bicgstab3 digest {d3} != sequential bicgstab {d0}"
    assert r3 == r0, f"bicgstab3 history {r3[-1]} != sequential {r0[-1]}"

    # Verify gbatch + pseg 4 + span 3 keeps multi-RHS same-map ldrs in one segment (enables 1x matrix read + CFD_G3)
    multi_same_map = 0
    for ins in m3.mir:
        if ins[0] != "seg":
            continue
        maps = [u[4] for b in ins[1] if b[0] == "blk" for u in b[1] if u[0] == "ldr" and u[4] is not None]
        for k in range(len(maps) - 1):
            if maps[k] == maps[k + 1]:
                multi_same_map += 1
    assert multi_same_map > 0, "gbatch span-src split multi-RHS same-map gathers into separate segments"

    # Broken arm: corrupting Uy slot-0 gather must change state digest and degrade residuals
    _, rb, db = _run("bicgstab3", "bicgstab", ubreak=True, n=2)
    assert db != d3, "broken arm produced identical digest"
    assert rb[-1]["U"] > r3[-1]["U"] * 1.1 or rb[-1]["p"] != r3[-1]["p"]


@pytest.mark.parametrize("usolve,tsolve,ucad", [
    ("jacobi3", "jacobi", 1),
    ("jacobi3", "jacobi", 2),
    ("mr3", "mr", 1),
])
def test_regrade_solvers_devsim_and_broken_arm(usolve, tsolve, ucad):
    """Coupled Jacobi/MR solvers converge finitely and pass DevSim; broken arm fails."""
    _, rows, dig = _run(usolve, tsolve, ucad=ucad, n=2, devsim=True)
    for row in rows:
        for k in ("U", "p", "k", "omega"):
            assert np.isfinite(row[k]), f"{usolve} non-finite {k}"
    assert rows[-1]["U"] < rows[0]["U"], f"{usolve} did not reduce U residual"
    if ucad == 1:
        _, rb, db = _run(usolve, tsolve, ucad=ucad, ubreak=True, n=2)
        assert db != dig, f"{usolve} broken arm matched clean digest"

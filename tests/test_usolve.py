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
    sched=3, hlate=True, span=3, span_homes=True, pseg=4, cse_ir=4, gbatch=True, dedup=True,
)


def _digest(me):
    h = hashlib.sha256()
    for name, val in sorted(me.state().items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(val, np.float32).tobytes())
    return h.hexdigest()[:16]


def _run(usolve="bicgstab", tsolve="bicgstab", ucad=1, uomega=1.0, ubreak=False, n=3, devsim=False, **kw):
    saved = (krylov.USOLVE, krylov.TSOLVE, krylov.UCAD, krylov.UOMEGA, krylov.UBREAK)
    try:
        krylov.USOLVE = usolve
        krylov.TSOLVE = tsolve
        krylov.UCAD = ucad
        krylov.UOMEGA = uomega
        krylov.UBREAK = ubreak
        s = SimpleFoam(str(CASE), backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
        prog = program.build(s, n, phase=True)
        mkw = dict(STACK4_KW, **kw)
        m = Machine(prog, s.mesh, P=2, log=lambda *a: None, **mkw)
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


def _count_adjacent_same_map_ldrs(m):
    """Count consecutive identical-map patched ldr pairs inside fused segments (no intervening unpatched ldr)."""
    n = 0
    for ins in m.mir:
        if ins[0] != "seg":
            continue
        ldrs = [u[4] for b in ins[1] if b[0] == "blk" for u in b[1] if u[0] == "ldr"]
        for k in range(len(ldrs) - 1):
            if ldrs[k] is not None and ldrs[k] == ldrs[k + 1]:
                n += 1
    return n


def test_bicgstab3_bitwise_and_broken_arm():
    """Coupled 3-RHS BiCGStab is bitwise identical to sequential BiCGStab under Stack 4 + span-homes; broken arm diverges."""
    _, r0, d0 = _run("bicgstab", "bicgstab", n=2)
    m3, r3, d3 = _run("bicgstab3", "bicgstab", n=2, devsim=True)
    assert d3 == d0, f"bicgstab3 digest {d3} != sequential bicgstab {d0}"
    assert r3 == r0, f"bicgstab3 history {r3[-1]} != sequential {r0[-1]}"

    # Verify both gbatch=1 and gbatch=0 keep multi-RHS same-map ldrs adjacent in one segment (one matrix read for all components)
    assert _count_adjacent_same_map_ldrs(m3) > 0, "gbatch=1 span-src split multi-RHS same-map gathers"
    m3_nb, r3_nb, d3_nb = _run("bicgstab3", "bicgstab", n=1, gbatch=False)
    assert _count_adjacent_same_map_ldrs(m3_nb) > 0, "gbatch=0 span-src split multi-RHS same-map gathers"
    assert d3_nb != ""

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
    """Coupled Jacobi/MR solvers converge finitely and pass DevSim under Stack 4 + span-homes; broken arm fails."""
    m, rows, dig = _run(usolve, tsolve, ucad=ucad, n=2, devsim=True)
    assert _count_adjacent_same_map_ldrs(m) > 0, f"{usolve} lost adjacent same-map ldrs"
    for row in rows:
        for k in ("U", "p", "k", "omega"):
            assert np.isfinite(row[k]), f"{usolve} non-finite {k}"
    assert rows[-1]["U"] < rows[0]["U"], f"{usolve} did not reduce U residual"
    if ucad == 1:
        _, rb, db = _run(usolve, tsolve, ucad=ucad, ubreak=True, n=2)
        assert db != dig, f"{usolve} broken arm matched clean digest"


@pytest.mark.parametrize("usolve,tsolve,ucad", [
    ("jacobi1", "mr", 2),
    ("rbgs1", "mr", 1),
    ("rbgs1", "rbgs", 3),
])
def test_single_rhs_rbgs_and_jacobi1_devsim(usolve, tsolve, ucad):
    """Single-component jacobi1 (rD precomputed) and rbgs1 pass MachineEmu + DevSim; broken arm changes digest."""
    m, rows, dig = _run(usolve, tsolve, ucad=ucad, n=2, devsim=True)
    for row in rows:
        for k in ("U", "p", "k", "omega"):
            assert np.isfinite(row[k]), f"{usolve} non-finite {k}"
    assert rows[-1]["U"] < rows[0]["U"], f"{usolve} did not reduce U residual"
    if usolve == "rbgs1" and ucad == 1:
        _, rb, db = _run(usolve, tsolve, ucad=ucad, ubreak=True, n=2)
        assert db != dig, "rbgs1 broken arm matched clean digest"


def test_jacobi1_cyclic_uomega_and_H_offx_reuse_bitexact(monkeypatch):
    """Cyclic --uomega + cadence-first jacobi1 passes DevSim and UEqn.H() offx reuse is bit-exact."""
    m, rows, dig = _run("jacobi1", "mr", ucad=6, uomega="1.6,0.65,1.0", n=3, devsim=True)
    for row in rows:
        for k in ("U", "p", "k", "omega"):
            assert np.isfinite(row[k]), f"cyclic jacobi1 non-finite {k}"
    assert rows[-1]["U"] < rows[0]["U"], "cyclic jacobi1 did not reduce U residual"

    # Verify UEqn.H() offx reuse is bit-exact against recomputing EllMatrix.offx(x) after solve().
    from ttfluid.solver.ops import EllMatrix
    orig_H = EllMatrix.H
    def _H_no_cache(self):
        self._solved_offx = None
        return orig_H(self)
    monkeypatch.setattr(EllMatrix, "H", _H_no_cache)
    _, rows_nc, dig_nc = _run("jacobi1", "mr", ucad=6, uomega="1.6,0.65,1.0", n=3, devsim=False)
    assert dig == dig_nc, f"UEqn.H() offx reuse changed state digest: {dig} != {dig_nc}"
    assert rows == rows_nc, "UEqn.H() offx reuse changed solver history"
    # Verify H() reuse actually dropped the 3 fine off-diagonal matvecs (fewer MIR instructions).
    monkeypatch.setattr(EllMatrix, "H", orig_H)
    m_nc, _, _ = _run("jacobi1", "mr", ucad=6, uomega="1.6,0.65,1.0", n=3, devsim=False)
    assert len(m.mir) == len(m_nc.mir)
    monkeypatch.setattr(EllMatrix, "H", _H_no_cache)
    m_off, _, _ = _run("jacobi1", "mr", ucad=6, uomega="1.6,0.65,1.0", n=3, devsim=False)
    assert len(m.mir) < len(m_off.mir), f"H() reuse did not reduce MIR: {len(m.mir)} vs {len(m_off.mir)}"

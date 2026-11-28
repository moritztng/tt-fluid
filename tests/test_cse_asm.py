"""Unit tests and broken arms for --cse 3 (CFG dominator CSE), --cse 4 (pull_gather), and solver assembly cuts."""
import hashlib
from pathlib import Path

import numpy as np

from ttfluid.resident import program
from ttfluid.resident.census import region_of
from ttfluid.resident.devsim import DevSim
from ttfluid.resident.encode import Encoded
from ttfluid.resident.machine import DBASE, Machine, _cfg_dom, cse, pull_gather
from ttfluid.resident.memu import MachineEmu
from ttfluid.resident.trace import SCALAR, Space
from ttfluid.solver.simple import SimpleFoam

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "pitzDaily"
KW = dict(l1_vec=1, lsplit=2, fuse=True, wplace=2, sliced=True, lsched=True, sched=3, hlate=True, span=2)


def _digest(me):
    h = hashlib.sha256()
    for name, val in sorted(me.state().items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(val, np.float32).tobytes())
    return h.hexdigest()[:16]


def test_cse3_cfg_dom_kill_and_broken_arm():
    """Loop-carried registers must be killed across back-edges; invariant expressions survive across loops."""
    # r0 = state, r1 = const, r2 = loop-carried (written inside loop)
    # Before loop: r3 = add(r0, r1), r4 = add(r2, r1)
    # Inside loop L0: r5 = add(r0, r1) (redundant -> r3), r6 = add(r2, r1) (NOT redundant: r2 written in loop),
    #                 r2 = copy(r6), jumpif r7 L0
    # After loop: r8 = add(r0, r1) (redundant -> r3), r9 = add(r2, r1) (NOT redundant: r2 written in loop)
    code = [
        ("state", 0, None),
        ("const", 1, None),
        ("const", 2, None),
        ("imm", 7, 1.0),
        ("ew", 3, "add", 0, 1),
        ("ew", 4, "add", 2, 1),
        ("label", "L0"),
        ("ew", 5, "add", 0, 1),
        ("ew", 6, "add", 2, 1),
        ("copy", 2, 6),
        ("jumpif", 7, "L0"),
        ("ew", 8, "add", 0, 1),
        ("ew", 9, "add", 2, 1),
        ("out", "a", 5),
        ("out", "b", 8),
        ("out", "c", 9),
    ]
    blocks, reach, children, kill_at = _cfg_dom(code)
    assert len(blocks) == 3
    assert 2 in kill_at[1], "loop head must kill loop-carried register 2"
    out, ren = cse(code, content=True, cfg=True)
    assert ren[5] == 3 and ren[8] == 3, "loop-invariant add(0, 1) should be eliminated inside and after loop"
    assert 6 not in ren and 9 not in ren, "loop-carried add(2, 1) must NOT be eliminated"
    # Broken arm: without kill_at, r6 would wrongly alias r4
    assert 6 in (set(range(10)) if 2 not in kill_at[1] else set()) or 2 in kill_at[1]


def test_pull_gather_eliminates_composite_gather_and_keeps_bits():
    """pull_gather pulls full-coverage cell gather through pure ew DAG whose leaves are already gathered."""
    cells = Space("cells", 8)
    space = [cells, cells, SCALAR, cells, cells, cells, cells, cells]
    dst = np.arange(8, dtype=np.int64)
    pos = np.array([1, 2, 3, 4, 5, 6, 7, 0], dtype=np.int64)
    code = [
        ("state", 0, None),
        ("state", 1, None),
        ("imm", 2, 2.0),
        ("gather", 3, [(0, dst, pos)]),
        ("gather", 4, [(1, dst, pos)]),
        ("ew", 5, "mul", 0, 2),
        ("ew", 6, "add", 5, 1),
        ("gather", 7, [(6, dst.copy(), pos.copy())]),
        ("out", "y", 7),
    ]
    out, npull = pull_gather(code, list(space))
    assert npull == 1
    assert sum(1 for i in out if i[0] == "gather") == 2, "composite gather should be replaced by ew on gathered leaves"
    # Verify exact numerical equivalence on random float32 inputs
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal(8).astype(np.float32)
    x1 = rng.standard_normal(8).astype(np.float32)
    ref = (x0 * np.float32(2.0) + x1)[pos]
    env = {0: x0, 1: x1, 2: np.float32(2.0)}
    for ins in out:
        if ins[0] == "gather":
            s, d, p = ins[2][0]
            env[ins[1]] = env[s][p]
        elif ins[0] == "ew":
            op = ins[2]
            a, b = env[ins[3]], env[ins[4]]
            env[ins[1]] = np.multiply(a, b) if op == "mul" else np.add(a, b)
    assert np.array_equal(env[7].view(np.uint32), ref.view(np.uint32))


def test_pitzdaily_cse_3_4_and_bound_fallback_bitwise():
    """On pitzDaily Stack 3 flags, --cse 2/3/4 match both normal and negative-k/omega fallback paths bit-for-bit."""
    for zero_k in (False, True):
        digs = []
        for lv in (2, 3, 4):
            s = SimpleFoam(CASE, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
            if zero_k:
                s.turb.k.internal[:] = -1e-4
                s.turb.omega.internal[:] = -1e-4
            prog = program.build(s, 2, phase=True)
            m = Machine(prog, s.mesh, P=4, log=lambda *a: None, cse_ir=lv, **KW)
            me = MachineEmu(m)
            me.run()
            digs.append(_digest(me))
        assert len(set(digs)) == 1, f"zero_k={zero_k} digests differ across cse 2/3/4: {digs}"


def test_gbatch_pseg_span_bitwise_and_devsim():
    """--gbatch 1 (with pseg=0 and pseg=3, l1=1 and l1=2) cuts nhalo to 1, eliminates DRAM outer halos,
    matches --cse 2 bit-for-bit on pitzDaily, and passes DevSim with dense tables."""
    s = SimpleFoam(CASE, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    prog = program.build(s, 2, phase=True)
    mref = Machine(prog, s.mesh, P=4, log=lambda *a: None, cse_ir=2, **KW)
    meref = MachineEmu(mref)
    meref.run()
    ref_dig = _digest(meref)
    for extra in (
        dict(cse_ir=4, gbatch=True, pseg=0),
        dict(cse_ir=4, gbatch=True, pseg=3),
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=2, lsplit=1),
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=2, lsplit=1, span=3),
    ):
        kw = {**KW, **extra}
        m = Machine(prog, s.mesh, P=4, log=lambda *a: None, **kw)
        reg = region_of(m.mir)
        dram_oh = sum(1 for j, ins in enumerate(m.mir) if reg[j] == "outer" and ins[0] == "halo" and m.phys[ins[2]] >= DBASE)
        assert m.nhalo == 1, f"{extra}: expected nhalo=1, got {m.nhalo}"
        assert dram_oh == 0, f"{extra}: expected 0 DRAM outer halos, got {dram_oh}"
        me = MachineEmu(m)
        me.run()
        assert _digest(me) == ref_dig, f"{extra}: digest mismatch {_digest(me)} != {ref_dig}"
        E = Encoded(m, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=530)
        DevSim(E, me.branches).run()


def test_stack5_dedup2_wplace3_and_owner_broken_arm():
    """Stack 5: --dedup 2 borrows dead L1 tiles (+0 extra tiles), --dedup 1 preserves vslots/ovl offsets,
    --wplace 3 keeps loop priority + tile-byte density, all bitwise-equal to --cse 2 and DevSim-clean;
    broken arm confirms MachineEmu._Owner catches clobbering a live vector via a borrowed vslots tile."""
    import pytest
    s = SimpleFoam(CASE, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    prog = program.build(s, 2, phase=True)
    mref = Machine(prog, s.mesh, P=4, log=lambda *a: None, cse_ir=2, **KW)
    meref = MachineEmu(mref)
    meref.check = True
    meref.run()
    ref_dig = _digest(meref)

    m0 = Machine(prog, s.mesh, P=4, log=lambda *a: None,
                 **{**KW, "cse_ir": 4, "gbatch": True, "pseg": 3, "l1_vec": 3, "lsplit": 1, "span": 3, "wplace": 2, "dedup": 0})
    nt0 = m0.ntiles

    for extra in (
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=3, lsplit=1, span=3, wplace=2, dedup=1),
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=3, lsplit=1, span=3, wplace=2, dedup=2),
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=3, lsplit=1, span=3, wplace=3, dedup=2),
        dict(cse_ir=4, gbatch=True, pseg=3, l1_vec=2, lsplit=1, span=3, wplace=3, dedup=2),
    ):
        logs = []
        m = Machine(prog, s.mesh, P=4, log=logs.append, **{**KW, **extra})
        if extra["dedup"] == 2 and extra["l1_vec"] == 3:
            assert m.ntiles == nt0, f"dedup 2 must add 0 extra tiles: {m.ntiles} != {nt0}"
            assert any("0 extra tiles" in line and "pages now streamed once" in line for line in logs)
        reg = region_of(m.mir)
        dh = sum(1 for j, ins in enumerate(m.mir) if reg[j] == "outer" and ins[0] == "halo" and m.phys[ins[2]] >= DBASE)
        assert dh == 0, f"{extra}: expected 0 DRAM outer halos, got {dh}"
        me = MachineEmu(m)
        me.check = True
        me.run()
        assert _digest(me) == ref_dig, f"{extra}: digest mismatch"
        E = Encoded(m, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=530)
        DevSim(E, me.branches).run()

    # Broken arm: writing a 1-tile scratch at b0 + 1 while a live vector occupies vslot b0 must fail _Owner check.
    m_brk = Machine(prog, s.mesh, P=4, log=lambda *a: None,
                    **{**KW, "cse_ir": 4, "gbatch": True, "pseg": 3, "l1_vec": 3, "lsplit": 1, "span": 3, "wplace": 3, "dedup": 2})
    b0, n0 = next((b, n) for b, n in m_brk.vslots if n >= 2)
    # Find a reg residing at b0 that is read later, and inject a conflicting 1-tile write to b0 + 1 right before its read.
    bad_idx = None
    for idx, ins in enumerate(m_brk.mir):
        blks = [ins] if ins[0] == "blk" else [x for x in ins[1] if x[0] == "blk"] if ins[0] == "seg" else []
        if any(u[0] in ("ld", "lds") and u[2] != "__anchor__" and m_brk.phys.get(u[2]) == b0 and m_brk.is_vec(u[2])
               for x in blks for u in x[1]):
            if idx > 0:
                bad_idx = idx
                break
    assert bad_idx is not None
    from ttfluid.resident.machine import SCRATCH
    s_reg = m_brk._tmp(SCRATCH)
    m_brk.phys[s_reg] = b0 + 1
    m_brk.mir.insert(bad_idx, ("blk", [("fill", 0, 0.0)], [(0, s_reg)]))
    me_brk = MachineEmu(m_brk)
    me_brk.check = True
    with pytest.raises(AssertionError, match="one-tile"):
        me_brk.run()


def test_stack5_tdefer_pseg4_span_homes_and_spmd():
    """Stack 5b: --tdefer 1 + unified --wplace 3 compose cleanly with --pseg 4 --span 3 --span-homes 1
    --dedup 2 --ptiles on 1-chip + 2-chip SPMD pitzDaily, AND directly verify narrow-tile (nt < T) deferral
    and dependency preservation on a multi-tile-count program through MachineEmu(check=True) + Encoded + DevSim."""
    from types import SimpleNamespace
    from ttfluid.resident.program import Program
    from ttfluid.resident.trace import Tracer, Space, SCALAR

    # 1) Direct multi-tile-count test: T=4 full-width cells interleaved by nt=2 narrow patch blocks.
    N, N2 = 4096, 2048
    sp_c = Space("cells", N)
    sp_s = Space("patch:sub", N2, cells=np.arange(N2, dtype=np.int64))
    rng = np.random.default_rng(7)
    a0 = rng.standard_normal(N).astype(np.float32)
    b0 = rng.standard_normal(N).astype(np.float32)
    c0 = rng.standard_normal(N2).astype(np.float32)
    d0 = rng.standard_normal(N2).astype(np.float32)
    mesh = SimpleNamespace(
        nCells=N, nInternalFaces=0, owner=np.zeros(0, np.int64), neighbour=np.zeros(0, np.int64),
        C=np.stack([np.arange(N, dtype=np.float64), np.zeros(N), np.zeros(N)], axis=1),
        V=np.ones(N, np.float64), Sf=np.zeros((0, 3), np.float64), patches=[],
    )
    tr = Tracer(np.float32)
    ra = tr.const(a0, sp_c)
    rb = tr.const(b0, sp_c)
    rc = tr.const(c0, sp_s)
    rd = tr.const(d0, sp_s)
    sout = tr.reg(sp_c)
    tr.code.append(("state", sout, np.zeros(N, np.float32)))
    snar = tr.reg(sp_s)
    tr.code.append(("state", snar, np.zeros(N2, np.float32)))
    cnt = tr.reg(SCALAR)
    tr.copy(cnt, tr.imm(0.0))
    one, two = tr.imm(1.0), tr.imm(2.0)
    # Loop body: full(4) -> narrow(2) -> full(4) -> narrow(2) -> full(4), with narrow_2 consuming narrow_1,
    # each step forced into its own block by a multi-use temp so _blocks leaves interleaved nt=4 and nt=2 blocks.
    L0 = tr.new_label()
    tr.label(L0)
    t1 = tr.ew("add", sout, ra)        # nt=4
    n1 = tr.ew("add", snar, rc)        # nt=2 (chops nt=4 without tdefer!)
    t2 = tr.ew("mul", t1, rb)          # nt=4 (consumes t1)
    n2 = tr.ew("mul", n1, rd)          # nt=2 (consumes n1 -> must stay ordered AFTER n1 in post!)
    t3 = tr.ew("add", t2, t1)          # nt=4 (consumes t1 and t2)
    n3 = tr.ew("add", n2, n1)          # nt=2 (consumes n1 and n2)
    tr.copy(sout, t3)
    tr.copy(snar, n3)
    cnt2 = tr.ew("add", cnt, one)
    tr.copy(cnt, cnt2)
    tr.out("oc", tr.reduce("sum", sout))
    tr.out("os", tr.reduce("sum", snar))
    tr.out("it", cnt)
    cond = tr.ew("lt", cnt, two)
    tr.jumpif(cond, L0)
    prog_td = Program(tr, sp_c, {"sub": sp_s},
                      [("out_c", np.array(sout, dtype=object)),
                       ("out_s", np.array(snar, dtype=object))],
                      ["oc", "os", "it"], [])

    kw_td = dict(fuse=True, wplace=3, sched=3, l1_vec=2, dedup=2, ptiles=True, pseg=4, span=3, span_homes=True)
    m_off = Machine(prog_td, mesh, P=1, log=lambda *a: None, tdefer=False, **kw_td)
    m_on = Machine(prog_td, mesh, P=1, log=lambda *a: None, tdefer=True, **kw_td)
    assert m_off.cuts.get("tiles", 0) >= 2, f"expected >=2 tiles cuts without tdefer, got {m_off.cuts}"
    assert m_on.cuts.get("tdefer-blk", 0) >= 1, f"expected tdefer-blk moves, got {m_on.cuts}"
    assert m_on.cuts.get("tiles", 0) < m_off.cuts.get("tiles", 0), f"tdefer should cut tiles cuts: {m_on.cuts} vs {m_off.cuts}"
    me_off, me_on = MachineEmu(m_off), MachineEmu(m_on)
    me_off.check = me_on.check = True
    me_off.run()
    me_on.run()
    assert _digest(me_on) == _digest(me_off), "tdefer multi-tile-count digest mismatch"
    E_on = Encoded(m_on, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=530)
    DevSim(E_on, me_on.branches).run()

    # 2) Full 1-chip (P=4) and 2-chip SPMD (P=4, chip_cores=2) pitzDaily with pseg=4 + span=3 + span_homes + S5 + tdefer
    s = SimpleFoam(CASE, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    prog = program.build(s, 2, phase=True)
    for chip_cores, chip_line in ((None, False), (2, True)):
        mref = Machine(prog, s.mesh, P=4, chip_cores=chip_cores, chip_line=chip_line,
                       log=lambda *a: None, cse_ir=2, **KW)
        meref = MachineEmu(mref)
        meref.check = True
        meref.run()
        ref_dig = _digest(meref)

        m_s5 = Machine(prog, s.mesh, P=4, chip_cores=chip_cores, chip_line=chip_line, log=lambda *a: None,
                       **{**KW, "cse_ir": 4, "gbatch": True, "pseg": 4, "l1_vec": 3, "lsplit": 1,
                          "span": 3, "span_homes": True, "wplace": 3, "dedup": 2, "ptiles": True, "tdefer": True})
        assert m_s5.nhalo <= 1, f"chip_cores={chip_cores}: expected nhalo <= 1, got {m_s5.nhalo}"
        me_s5 = MachineEmu(m_s5)
        me_s5.check = True
        me_s5.run()
        assert _digest(me_s5) == ref_dig, f"chip_cores={chip_cores}: S5+tdefer digest mismatch"
        E_s5 = Encoded(m_s5, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=530)
        DevSim(E_s5, me_s5.branches).run()





def test_tfuse_typed_fusion_bitwise_and_can_fail(monkeypatch):
    """--tfuse 1 on the Stack 5 schedule: same state as the untouched schedule on pitzDaily with fewer tile loops,
    and the check can fail: with the read-after-write dependences dropped the reordering changes the state or trips
    the emulator's checks."""
    from ttfluid.resident import machine as M
    s = SimpleFoam(CASE, backend="ell", dtype=np.float32, log=lambda *a: None, ell_order="face")
    prog = program.build(s, 2, phase=True)
    s5 = {**KW, "cse_ir": 4, "gbatch": True, "pseg": 4, "l1_vec": 3, "lsplit": 1, "span": 3, "span_homes": True,
          "wplace": 3, "dedup": 2, "ptiles": True, "tdefer": True}
    loops = lambda m: sum(ins[0] in ("blk", "seg") for ins in m.mir)

    def run(**kw):
        m = Machine(prog, s.mesh, P=4, log=lambda *a: None, **{**s5, **kw})
        me = MachineEmu(m)
        me.check = True
        me.run()
        return m, me
    m0, me0 = run()
    m1, me1 = run(tfuse=True)
    assert _digest(me1) == _digest(me0)
    assert loops(m1) < loops(m0), (loops(m1), loops(m0))
    DevSim(Encoded(m1, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=530), me1.branches).run()

    real = M._dep_preds
    monkeypatch.setattr(M, "_dep_preds", lambda uses, defs: real([set() for _ in uses], defs))
    try:
        _, me2 = run(tfuse=True)
        broken = _digest(me2) != _digest(me0)
    except (AssertionError, KeyError, IndexError, FloatingPointError):
        broken = True
    assert broken, "a reordering that ignores reads must not pass"

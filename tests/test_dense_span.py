"""`--tabdense` and `--span` move no value: on pitzDaily the emulator's last row is the control's, on one chip and on
two, the streamed-table check (`--tscheck`) decodes every dense table back to its map, and a table with swapped lanes
(`--tabdense-break`) fails that check. The emulator does not read the streamed tables, so `--tscheck` is the CPU gate
for a dense table's content; on a device the gate is the state compare against a run without the flags."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("--arch bh --layout rcb --l1 1 --wplace 2 --gw 1 --nsh 1 --page 16 --nwin 1024 --tabstream --lsched --phase "
         "--sliced --fuse --cse 1 --hlate 1 --strips --cores 2").split()
DENSE = "--tabdense 1 --span 2 --tscheck".split()


def run(*extra):
    return subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2", "--case", str(ROOT / "cases" / "pitzDaily"),
                           *FLAGS, *extra, "--emuonly", "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True, timeout=900)


def last_row(r):
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
def test_dense_tables_and_span_keep_the_result(mesh):
    ref = last_row(run("--mesh", mesh))
    r = run("--mesh", mesh, *DENSE, "--emu-check")
    assert last_row(r) == ref
    served = re.search(r"span: (\d+) gathers read the L1 span", r.stdout)
    dense = re.search(r"tabdense 1: \d+ twin maps, (\d+) of \d+ \(core, twin\) tables dense", r.stdout)
    assert served and int(served.group(1)) > 0, "no gather read the span: the test did not exercise it"
    assert dense and int(dense.group(1)) > 0, "no dense table was built: the test did not exercise it"
    assert "tabstream check: streamed walk == cursor walk" in r.stdout


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
@pytest.mark.parametrize("l1", ["2", "1"])
def test_span3_shares_colour_0_and_keeps_the_result(mesh, l1):
    # --tiles 20 forces T=20 > nsmall/3 so vectors spill to DRAM and --span 3 exercises both colour 0 sharing and Krylov loops
    ref = last_row(run("--mesh", mesh, "--tiles", "20", "--l1", l1, "--lsplit", "2", "--cse", "2"))
    r = run("--mesh", mesh, "--tiles", "20", "--l1", l1, "--lsplit", "2", "--cse", "2",
            "--tabdense", "1", "--span", "3", "--tscheck", "--emu-check")
    assert last_row(r) == ref
    served = re.search(r"span 3: (\d+) gathers read colour 0", r.stdout)
    dense = re.search(r"tabdense 1: \d+ twin maps, (\d+) of \d+ \(core, twin\) tables dense", r.stdout)
    assert served and int(served.group(1)) > 0, "no gather read colour 0: the test did not exercise --span 3"
    assert dense and int(dense.group(1)) > 0, "no dense table was built under --span 3"
    assert "tabstream check: streamed walk == cursor walk" in r.stdout


def test_a_broken_dense_table_fails_the_check():
    r = run("--mesh", "1,1", *DENSE, "--tabdense-break", "8")
    assert r.returncode != 0
    assert "dense index differs" in r.stderr
    r3 = run("--mesh", "1,1", "--tiles", "20", "--l1", "2", "--lsplit", "2", "--cse", "2",
             "--tabdense", "1", "--span", "3", "--tscheck", "--tabdense-break", "8")
    assert r3.returncode != 0
    assert "dense index differs" in r3.stderr


@pytest.mark.parametrize("span", ["2", "3"])
def test_pseg4_seg_fuse_keeps_result_and_disjoint_phys(span):
    """_seg_fuse may collapse a 2-block pseg segment into a single blk with a patched ldr;
    _allocate must keep the dead ldr source physically disjoint from dst, and Encoded asserts it."""
    ref = last_row(run("--mesh", "1,1", "--tiles", "20", "--l1", "2", "--lsplit", "1", "--cse", "2"))
    r = run("--mesh", "1,1", "--tiles", "20", "--l1", "2", "--lsplit", "1", "--cse", "2",
            "--pseg", "4", "--tabdense", "1", "--span", span, "--tscheck", "--emu-check")
    assert last_row(r) == ref
    assert "tabstream check: streamed walk == cursor walk" in r.stdout


def test_encode_catches_nonlocal_ldr_phys_overlap():
    """Broken-arm for Encoded's physical-tile hazard guard: colliding phys[src]==phys[dst] in a patched ldr blk fails."""
    import numpy as np
    import ttfluid.resident.trace as tr
    from ttfluid.resident.encode import Encoded
    from ttfluid.resident.machine import Machine
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    tr.FIELD_MAJOR = True
    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32, log=lambda *x: None, ell_order="face")
    prog = build(s, 1, phase=True)
    m = Machine(prog, s.mesh, 3, layout="rcb", tiles=20, chip_cores=3, chip_line=True,
                l1_vec=2, fuse=True, redm=True, sched=3, wplace=2,
                lsched=True, sliced=True, cse_ir=2, hlate=True, pseg=4, span=2, lsplit=1, log=lambda *x: None)
    # Clean machine encodes cleanly
    Encoded(m, tab_stream=True, tab_dense=530, phase=prog.phase_at)
    # Inject a physical-tile collision on a patched ldr blk (different virtual regs, same phys)
    hit = next((ins for ins in m.mir if ins[0] == "blk" and ins[2] and
                any(u[0] == "ldr" and u[4] is not None and u[5] for u in ins[1])), None)
    assert hit is not None, "no standalone patched ldr blk found to exercise guard"
    u = next(u for u in hit[1] if u[0] == "ldr" and u[4] is not None and u[5])
    src = u[2] if u[2] is not None else u[5][0][0]
    dst = hit[2][0][1]
    assert src != dst and m.phys[src] != m.phys[dst]
    m.phys[dst] = m.phys[src]
    with pytest.raises(AssertionError, match="overlaps loop store"):
        Encoded(m, tab_stream=True, tab_dense=530, phase=prog.phase_at)


def test_span3_fixed_point_and_span_homes_bitwise_devsim():
    """--span 3 fixed-point eviction leaves 0 outside-loop single-source DRAM patched ldrs, and --span-homes 1
    cuts DRAM slots/traffic (0 p_solve DRAM writes at l1=4) while staying bit-exact under MachineEmu + DevSim."""
    import numpy as np
    import ttfluid.resident.trace as tr
    from ttfluid.resident.devsim import DevSim
    from ttfluid.resident.encode import Encoded
    from ttfluid.resident.machine import DBASE, Machine
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    tr.FIELD_MAJOR = True
    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32, log=lambda *x: None, ell_order="face")
    prog = build(s, 2, phase=True)
    base_kw = dict(layout="rcb", tiles=20, chip_cores=3, chip_line=True, fuse=True, redm=True,
                   sched=3, wplace=2, lsched=True, sliced=True, hlate=True, log=lambda *x: None)
    m_ref = Machine(prog, s.mesh, 3, l1_vec=2, lsplit=2, cse_ir=2, **base_kw)
    me_ref = MachineEmu(m_ref)
    me_ref.run()

    def out_loop_dram_ldr(m):
        skip = {k for _, _, lo, hi in m._loop_regions(m.mir) for k in range(lo, hi + 1)}
        n = 0
        for i, ins in enumerate(m.mir):
            if i in skip or ins[0] not in ("blk", "seg"):
                continue
            blks = [b for b in (ins[1] if ins[0] == "seg" else [ins]) if b[0] == "blk"]
            sdefs = {r for b in blks for _, r in b[2]}
            for b in blks:
                for u in b[1]:
                    if u[0] == "ldr" and u[4] is not None and u[2] is not None and u[2] in m.dram:
                        if u[2] not in m.alias and u[2] not in sdefs and all(x == u[2] for x, _ in u[5]) and u[4] in m.base:
                            n += 1
        return n

    # 1. --span 3 fixed-point: 0 evicted outside-loop single-source DRAM patched ldrs (both gbatch=False and gbatch=True)
    for gb in (False, True):
        m = Machine(prog, s.mesh, 3, l1_vec=2, lsplit=2, cse_ir=4, gbatch=gb, pseg=4, span=3, **base_kw)
        assert out_loop_dram_ldr(m) == 0, f"gbatch={gb}: outside-loop DRAM patched ldrs missed --span 3"
        me = MachineEmu(m)
        me.run()
        assert me.history == me_ref.history
        for k, v in me_ref.state().items():
            assert np.array_equal(me.state()[k].view(np.uint32), v.view(np.uint32)), f"gbatch={gb} state {k}"
        DevSim(Encoded(m, page=True, pdev=3, tab_stream=True, tab_sort=True, tab_dense=530), me.branches).run()

    # 2. --span-homes 1: strictly fewer DRAM slots, 0 DRAM writes in p_solve at l1=4, bitwise + DevSim
    m_off = Machine(prog, s.mesh, 3, l1_vec=2, lsplit=2, cse_ir=4, gbatch=True, pseg=4, span=3, span_homes=False, **base_kw)
    for l1v in (2, 4):
        m = Machine(prog, s.mesh, 3, l1_vec=l1v, lsplit=2, cse_ir=4, gbatch=True, pseg=4, span=3, span_homes=True, **base_kw)
        if l1v == 2:
            assert m.ndram < m_off.ndram, f"span_homes=True did not cut ndram ({m.ndram} vs {m_off.ndram})"
        if l1v == 4:
            p_dw = 0
            for _, _, lo, hi in m._loop_regions(m.mir):
                pa = [prog.phase_at[ins[1]] for ins in m.mir[:lo + 1] if ins[0] == "label" and ins[1] in prog.phase_at]
                if pa and pa[-1] == "p_solve":
                    for ins in m.mir[lo:hi + 1]:
                        if ins[0] in ("blk", "seg"):
                            for b in (ins[1] if ins[0] == "seg" else [ins]):
                                if b[0] == "blk":
                                    p_dw += sum(1 for _, r in b[2] if not isinstance(r, tuple) and m.phys.get(r, 0) >= DBASE)
            assert p_dw == 0, f"expected 0 DRAM writes in p_solve at l1=4 with span_homes=True, got {p_dw}"
        me = MachineEmu(m)
        me.run()
        assert me.history == me_ref.history
        for k, v in me_ref.state().items():
            assert np.array_equal(me.state()[k].view(np.uint32), v.view(np.uint32)), f"l1={l1v} state {k}"
        DevSim(Encoded(m, page=True, pdev=3, tab_stream=True, tab_sort=True, tab_dense=530), me.branches).run()


def test_amg_nonsplit_dense_tables_and_broken_arm():
    amg = "--amg --amg-kind matched --amg-stack".split()
    ref = last_row(run("--mesh", "1,1", *amg))
    r = run("--mesh", "1,1", *amg, *DENSE, "--emu-check")
    assert last_row(r) == ref
    assert "tabstream check: streamed walk == cursor walk" in r.stdout
    # confirm non-split and zero-fill 1-part L1 gathers in p_solve went through dense tables
    m = re.search(r"gcensus p_solve\s+gather 1-part l1\s+ops\s+\d+\s+local entries a core\s+(\d+)\s+through a dense table\s+(\d+)", r.stdout)
    assert m and int(m.group(2)) > 0, r.stdout[-2000:]
    # confirm --span 2 also serves multi-gather DRAM sources in AMG (l1=0 forces DRAM fine vectors)
    r0 = run("--mesh", "1,1", "--l1", "0", *amg, *DENSE, "--emu-check")
    assert last_row(r0) == ref
    assert "tabstream check: streamed walk == cursor walk" in r0.stdout
    bad = run("--mesh", "1,1", *amg, *DENSE, "--tabdense-break", "8")
    assert bad.returncode != 0
    assert "dense index differs" in bad.stderr


@pytest.mark.parametrize("mesh", ["1,1", "1,2"])
def test_amg_span3_pseg5_and_broken_arm(mesh):
    amg = "--l1 2 --lsplit 2 --cse 2 --amg --amg-kind matched --amg-stack".split()
    ref = last_row(run("--mesh", mesh, *amg))
    extra = "--span 3 --pseg 5 --bpatch 6 --tpat 3 --tabdense 1 --tscheck --devsim --emu-check".split()
    r = run("--mesh", mesh, *amg, *extra)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("red2 ")]
    assert got and got[-1] == ref
    assert "tabstream check: streamed walk == cursor walk" in r.stdout
    assert "devsim ok" in r.stdout
    sp = re.search(r"span 3: (\d+) gathers read colour 0", r.stdout)
    assert sp and int(sp.group(1)) > 0, r.stdout[-2000:]
    up = re.search(r"gcensus U_solve\s+page 1-part l1, window same l1\s+ops\s+\d+\s+local entries a core\s+(\d+)\s+through a dense table\s+(\d+)", r.stdout)
    assert up and int(up.group(2)) > 0, r.stdout[-2000:]
    if mesh == "1,1":
        bad = run("--mesh", mesh, *amg, *extra, "--tabdense-break", "8")
        assert bad.returncode != 0
        assert "dense index differs" in bad.stderr


def test_amg_composes_with_cse4_gbatch_span3():
    amg = "--l1 2 --lsplit 2 --amg --amg-kind matched --amg-stack".split()
    ref = last_row(run("--mesh", "1,1", "--cse", "2", *amg))
    for pseg in ("4", "5"):
        extra = ["--cse", "4", "--gbatch", "1", "--span", "3", "--pseg", pseg,
                 "--tabdense", "1", "--tscheck", "--devsim", "--emu-check"]
        r = run("--mesh", "1,1", *amg, *extra)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        got = [ln for ln in r.stdout.splitlines() if ln.startswith("red2 ")]
        assert got and got[-1] == ref
        assert "tabstream check: streamed walk == cursor walk" in r.stdout
        assert "devsim ok" in r.stdout
        assert re.search(r"gbatch: (\d+) outer gathers grouped", r.stdout)
        assert re.search(r"span 3: (\d+) gathers read colour 0", r.stdout)
    # S4P2 + pfuse (--pseg 4 --span 3 --span-homes 1) + AMG composition and broken arm
    pfuse_amg = ("--l1 3 --lsplit 1 --cse 4 --gbatch 1 --span 3 --span-homes 1 --pseg 4 "
                 "--tabdense 1 --amg --amg-kind matched --amg-stack --tscheck --devsim --emu-check").split()
    rp = run("--mesh", "1,1", *pfuse_amg)
    assert rp.returncode == 0, rp.stdout[-2000:] + rp.stderr[-2000:]
    gotp = [ln for ln in rp.stdout.splitlines() if ln.startswith("red2 ")]
    assert gotp and gotp[-1] == ref
    assert "tabstream check: streamed walk == cursor walk" in rp.stdout
    assert "devsim ok" in rp.stdout
    badp = run("--mesh", "1,1", *pfuse_amg, "--tabdense-break", "8")
    assert badp.returncode != 0
    assert "dense index differs" in badp.stderr
    # S4P2 + --l1 3 + --order boxu + AMG composition and broken arm
    boxu = ("--l1 3 --lsplit 1 --cse 4 --gbatch 1 --span 3 --pseg 5 --order boxu "
            "--tabdense 1 --amg --amg-kind matched --amg-stack --tscheck --devsim --emu-check").split()
    rb = run("--mesh", "1,1", *boxu)
    assert rb.returncode == 0, rb.stdout[-2000:] + rb.stderr[-2000:]
    assert "tabstream check: streamed walk == cursor walk" in rb.stdout
    assert "devsim ok" in rb.stdout
    bad = run("--mesh", "1,1", *boxu, "--tabdense-break", "8")
    assert bad.returncode != 0
    assert "dense index differs" in bad.stderr

"""Two-stage joint reductions (self.red2 + joint_red/redm): on 8+ chip meshes (K >= 8 or K * P > 1024),
up to 3 adjacent independent sums pack into both stages (scope 1 via bc, scope 2 in words 0..2 of the
existing 16-B XB chip block), cutting cross-chip reductions ~33% in PCG and ~30-40% in BiCGStab bit-exact."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ("--arch bh --mesh 2,4 --layout rcb --wplace 2 --gw 1 --nsh 1 --page 16 --tabstream "
        "--lsched --phase --sliced --fuse --hlate 1 --strips --tsort 1 --cores 4 --tiles 4 "
        "--l1 4 --lsplit 2 --cse 4 --gbatch 1 --pseg 4 --span 3 --span-homes 1 --tabdense 1 "
        "--red2 1 --emuonly --emu-check --tscheck --min-free-gb 0").split()


def _run(*extra):
    r = subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "case", "2",
         "--case", str(ROOT / "cases" / "pitzDaily"), *BASE, *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _last(out):
    return json.loads([l for l in out.splitlines() if l.startswith("red2 ")][-1].split(" last ", 1)[1])


def _phase_counts(out, phase):
    m = re.search(rf"emu phase {phase}\s+(.*)", out)
    assert m, f"missing phase {phase}"
    toks = m.group(1).split()
    return {toks[i]: int(toks[i + 1]) for i in range(0, len(toks), 2)}


def test_red2_joint_bitexact_and_devsim():
    ctl = _run("--redm", "0", "--jointred", "0")
    arm = _run("--redm", "1", "--devsim")
    assert _last(arm) == _last(ctl), (_last(arm), _last(ctl))
    assert "devsim ok" in arm

    p_ctl, p_arm = _phase_counts(ctl, "p_solve"), _phase_counts(arm, "p_solve")
    u_ctl, u_arm = _phase_counts(ctl, "U_solve"), _phase_counts(arm, "U_solve")
    assert p_arm.get("red2", 0) > 0 and u_arm.get("red2", 0) > 0
    # PCG drops 3 -> 2 two-stage reductions/it (-33%); BiCGStab drops ~30%
    p_tot_ctl = p_ctl["red"] + p_ctl.get("red2", 0)
    p_tot_arm = p_arm["red"] + p_arm.get("red2", 0)
    u_tot_ctl = u_ctl["red"] + u_ctl.get("red2", 0)
    u_tot_arm = u_arm["red"] + u_arm.get("red2", 0)
    assert p_tot_arm <= int(p_tot_ctl * 0.70), (p_tot_arm, p_tot_ctl)
    assert u_tot_arm <= int(u_tot_ctl * 0.75), (u_tot_arm, u_tot_ctl)


def test_red2_encode_scope_and_broken_arm():
    """Verify encoded B_RED carries scope=1/2 with count>1, and corrupting scope fails emulator parity."""
    import numpy as np
    from ttfluid.resident import encode as E
    from ttfluid.resident.machine import Machine, _red2_split
    from ttfluid.resident.memu import MachineEmu
    from ttfluid.resident.program import build
    from ttfluid.solver.simple import SimpleFoam

    s = SimpleFoam(str(ROOT / "cases" / "pitzDaily"), backend="ell", dtype=np.float32,
                   log=lambda *x: None, ell_order="face")
    prog = build(s, 1, phase=True)
    m = Machine(prog, s.mesh, 32, layout="rcb", tiles=4, chip_cores=4, red2=True, chip_line=True,
                l1_vec=4, fuse=True, redm=True, wplace=2, lsched=True, sliced=True, cse_ir=4,
                hlate=True, pseg=4, span=3, span_homes=True, lsplit=2, gbatch=True, log=lambda *a: None)
    assert m.red2 and m.joint_red
    scopes = {_red2_split(ins)[2] for ins in m.mir if ins[0] == "red2"}
    assert scopes == {1, 2}, f"expected both stage-1 and stage-2 joint reds, got {scopes}"

    enc = E.Encoded(m, page=True, pdev=4, tab_stream=True, tab_sort=True, tab_dense=1, arena=False)
    b, pc, seen = enc.b, 0, set()
    while pc < len(b):
        w = int(b[pc])
        op, more, scope = w & 0xff, (w >> 8) & 0xf, (w >> 12) & 0xf
        if op == E.B_RED:
            if more > 0:
                seen.add((more, scope))
            pc += 3 + 2 * more
        elif op == E.B_GATHER:
            pc += 3 + more
        elif op == E.B_SINK:
            pc += 2 + (int(b[pc + 1]) & 0xffff)
        elif op == E.B_SCAL:
            pc += 2 + int(b[pc + 1])
        else:
            pc += {E.B_HALO: 3, E.B_OUT: 3, E.B_FETCH: 4, E.B_JMP: 2, E.B_BRT: 3, E.B_PH: 1}.get(op, 1)
    assert any(sc == 1 for _, sc in seen) and any(sc == 2 for _, sc in seen), seen

    # Broken arm: corrupt scope=2 joint reductions to scope=1 so chips disagree on convergence branch
    s2 = [i for i, ins in enumerate(m.mir) if ins[0] == "red2" and _red2_split(ins)[2] == 2]
    assert s2
    orig = {i: m.mir[i] for i in s2}
    for i in s2:
        m.mir[i] = orig[i][:-1] + (1,)
    try:
        import pytest
        with pytest.raises(AssertionError, match="cores disagree on a branch"):
            MachineEmu(m).run()
    finally:
        for i, ins in orig.items():
            m.mir[i] = ins

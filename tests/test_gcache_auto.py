"""`--l1 auto` with default `--gcache -1` reserves `T + 1` gather-cache slots (matching runtime), while fixed `--l1`
retains the `min(6, T + 1)` feasibility floor so tight images whose runtime clamps `gcache` below `T + 1` still lower."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    "--arch bh --mesh 1,1 --cores 2 --layout rcb --tiles 12 --wplace 2 --gw 1 --nsh 1 "
    "--page 16 --nwin 1024 --ring 4 --tabstream --lsched --phase --sliced --fuse --cse 1 --hlate 1 "
    "--tabpin 0 --bscal 0 --jointred 0 --pseg 0 --lsplit 0 --span 0 --span-homes 0 --tdefer 0 --kfold 0 --deadpass 0 --min-free-gb 0"
).split()


def _plan(*extra):
    r = subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "synth", "1", *BASE, *map(str, extra)],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True, timeout=180,
    )
    return r.returncode, r.stdout + r.stderr


def _last_l1_auto(out):
    ms = re.findall(r"l1 auto: (\d+) vector slots in L1, CB bytes (\d+)", out)
    assert ms, out[-2000:]
    return int(ms[-1][0]), int(ms[-1][1])


def _cb_est(out):
    m = re.search(r"cb_bytes estimate (\d+)", out)
    assert m, out[-2000:]
    return int(m.group(1))


def test_l1_auto_reserves_full_gcache_and_fixed_l1_keeps_floor():
    # Measure exact cb_bytes at fixed l1=3 with gcache=6 vs gcache=13 (T=12 -> T+1=13).
    rc6, out6 = _plan("--l1", 3, "--gcache", 6, "--plan")
    assert rc6 == 0, out6[-2000:]
    cb_l3_g6 = _cb_est(out6)

    rc13, out13 = _plan("--l1", 3, "--gcache", 13, "--plan")
    assert rc13 == 0, out13[-2000:]
    cb_l3_g13 = _cb_est(out13)
    assert cb_l3_g13 - cb_l3_g6 == 7 * 4096

    # Pick an L1 budget where l1=3 fits gcache=7 (passes old 6-slot estimate) but starves gcache below T+1=13.
    budget = cb_l3_g6 + 4096
    assert cb_l3_g6 < budget < cb_l3_g13

    # Default --gcache -1 with --l1 auto must reserve T+1=13 slots and step down to l1=2, matching explicit --gcache 13.
    rc_auto, out_auto = _plan("--l1", "auto", "--gcache", -1, "--l1-bytes", budget, "--plan")
    assert rc_auto == 0, out_auto[-2000:]
    k_auto, cb_auto = _last_l1_auto(out_auto)

    rc_exp, out_exp = _plan("--l1", "auto", "--gcache", 13, "--l1-bytes", budget, "--plan")
    assert rc_exp == 0, out_exp[-2000:]
    k_exp, cb_exp = _last_l1_auto(out_exp)
    assert k_auto == k_exp == 2
    assert cb_auto == cb_exp <= budget

    # Control / broken-arm: explicit --gcache 6 on the same budget fits l1=3 (proves budget straddles 6 vs T+1).
    rc_g6, out_g6 = _plan("--l1", "auto", "--gcache", 6, "--l1-bytes", budget, "--plan")
    assert rc_g6 == 0, out_g6[-2000:]
    k_g6, _ = _last_l1_auto(out_g6)
    assert k_g6 == 3

    # Tight fixed --l1 3 with --gcache -1 must still pass --preflight (runtime clamps gcache to 7), while explicit
    # --gcache 13 on the same budget is refused.
    rc_fix, out_fix = _plan("--l1", 3, "--gcache", -1, "--l1-bytes", budget, "--preflight")
    assert rc_fix == 0 and "preflight ok:" in out_fix, out_fix[-2000:]

    rc_ref, out_ref = _plan("--l1", 3, "--gcache", 13, "--l1-bytes", budget, "--preflight")
    assert rc_ref != 0 and "over --l1-bytes" in out_ref, out_ref[-2000:]


def test_l1_auto_runs_tabdense_and_tscheck_after_shrink():
    rc, out = _plan("--l1", "auto", "--l1-bytes", 260000, "--tabdense", 1, "--tscheck", "--plan")
    assert rc == 0, out[-2000:]
    pos_auto = out.rfind("l1 auto:")
    pos_dense = out.find("tabdense 1:")
    pos_tscheck = out.find("tabstream check:")
    assert pos_auto >= 0 and pos_dense > pos_auto and pos_tscheck > pos_auto, out[-2000:]



def test_l1_auto_raises_page_to_hold_the_longest_tile_loop():
    # The synth plan's longest tile loop spans 1 code page, so --page 1 cannot hold it (the ring needs one more).
    rc, out = _plan("--l1", "auto", "--l1-bytes", 260000, "--page", 1, "--plan")
    assert rc == 0 and "l1 auto: --page raised to 2 (a tile loop spans 1 code pages)" in out, out[-2000:]
    # Same lowering as asking for the raised ring: the shrink lands on the same slots and bytes.
    rc2, out2 = _plan("--l1", "auto", "--l1-bytes", 260000, "--page", 2, "--plan")
    assert rc2 == 0 and "--page raised" not in out2, out2[-2000:]
    assert _last_l1_auto(out) == _last_l1_auto(out2)
    # A fixed --l1 keeps the refusal.
    rc_fix, out_fix = _plan("--l1", 3, "--page", 1, "--plan")
    assert rc_fix != 0 and "--page must exceed it" in out_fix, out_fix[-2000:]


def test_tabpin_auto_respects_explicit_l1_bytes():
    # Auto --tabpin on BH must never exceed an explicit --l1-bytes cap.
    r = subprocess.run(
        [sys.executable, "-m", "ttfluid.device.run_mesh", "synth", "1",
         "--arch", "bh", "--mesh", "1,1", "--cores", "2", "--layout", "rcb", "--tiles", "12",
         "--wplace", "2", "--gw", "1", "--nsh", "1", "--page", "16", "--nwin", "1024",
         "--tabstream", "--lsched", "--phase", "--sliced", "--fuse", "--cse", "1", "--hlate", "1",
         "--min-free-gb", "0", "--l1", "auto", "--l1-bytes", "260000", "--plan"],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True, timeout=180,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-2000:]
    assert _cb_est(out) <= 260000, out[-2000:]
    m = re.search(r"tabpin auto: \d+ words/core pinned in L1 \(CB bytes (\d+)\)", out)
    if m:
        assert int(m.group(1)) <= 260000, out[-2000:]

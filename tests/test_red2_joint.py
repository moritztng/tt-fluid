"""--red2-joint: joint sums on both stages of a two-stage reduction. On pitzDaily 2x2 --blocks with two-stage
reductions forced, the emulator runs the same history with and without it (same values, same fold order) and with
it executes fewer cross-core reductions; the count check fails if the flag stops grouping sums."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parent.parent
CASE_PITZ = ROOT / "cases" / "pitzDaily"


def _run(joint):
    cmd = [
        sys.executable, "-m", "ttfluid.device.run_mesh", "case", "3",
        "--case", str(CASE_PITZ), "--arch", "bh", "--cores", "4", "--mesh", "2,2", "--block2d", "--blocks",
        "--layout", "rcb", "--gw", "1", "--nsh", "1", "--fuse", "--sliced", "--lsched", "--hlate", "1",
        "--amg", "--amg-kind", "matched", "--amg-stack", "--amg-global", "--amg-min-core", "8",
        "--amg-shape", "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35",
        "--red2", "1", "--redm", "1", "--red2-joint", str(joint), "--emuonly", "--emu-check",
    ]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    hist = [ln for ln in r.stdout.splitlines() if ln.startswith("red2 True last")]
    top = next(ln for ln in r.stdout.splitlines() if ln.startswith("emu phase top"))
    nred = sum(int(x) for x in re.findall(r"\bred2? (\d+)", top))
    return hist, nred


def test_red2_joint_same_history_fewer_reductions():
    if not CASE_PITZ.exists():
        pytest.skip("pitzDaily case missing")
    h0, n0 = _run(0)
    h1, n1 = _run(1)
    assert h0 and h0 == h1
    assert n1 < n0, (n1, n0)

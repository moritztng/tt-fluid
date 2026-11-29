"""tools/amgcheck: the emulator's matched-AMG run of pitzDaily agrees step by step with the host solver running the
same aggregates, cycle and PCG, and the check fails when the host's cycle is another one (coarse weight 1 for 1.35)."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
SHAPE = "agg=4,fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=4,ac=30,w=1.35"


def test_amgcheck_passes_and_can_fail(tmp_path):
    refs = []
    for n in (1, 2):
        refs.append(str(tmp_path / f"it{n}.ref"))
        r = subprocess.run([sys.executable, "-m", "ttfluid.device.run_mesh", "case", str(n), "--case", "cases/pitzDaily",
                            "--arch", "bh", "--cores", "4", "--mesh", "1,2", "--layout", "rcb", "--gw", "1", "--nsh", "1",
                            "--fuse", "--sliced", "--lsched", "--hlate", "1", "--strips", "--amg", "--amg-kind", "matched",
                            "--amg-stack", "--amg-min-core", "8", "--amg-shape", SHAPE, "--emuonly", "--ref", refs[-1],
                            "--min-free-gb", "0"], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]

    def check(*extra):
        return subprocess.run([sys.executable, "-m", "ttfluid.tools.amgcheck", "cases/pitzDaily", "--mesh", "1,2", "--cores", "4",
                               "--amg-shape", SHAPE, "--fp32", "--states", "-", *refs, *extra],
                              cwd=ROOT, capture_output=True, text=True, timeout=600)
    ok = check()
    assert ok.returncode == 0 and "PASS 2 steps" in ok.stdout, ok.stdout + ok.stderr
    broken = check("--host-shape", SHAPE.replace("w=1.35", "w=1.0"))
    assert broken.returncode == 1 and "ITS OFF" in broken.stdout, broken.stdout + broken.stderr

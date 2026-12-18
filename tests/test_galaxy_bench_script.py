"""Hygiene of bench/galaxy/run_galaxy_k2.sh without a device.

Runs the script end to end with a Python shim that answers the solver calls
with an empty JSON envelope, then checks that chip groups reach the runs and
that no background sampler outlives the script.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "bench" / "galaxy" / "run_galaxy_k2.sh"

SHIM = """#!/bin/sh
# Solver calls (-u -m ttfluid / -u <bench script>) return after 2 s (so the clock sampler writes); everything else is real Python.
if [ "$1" = "-u" ]; then sleep 2; echo '{{}}'; exit 0; fi
exec {py} "$@"
"""


def _procs_mentioning(token: str) -> list[int]:
    hits = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if token in (d / "cmdline").read_bytes().decode(errors="replace"):
                hits.append(int(d.name))
        except OSError:
            pass
    return hits


def test_groups_reach_runs_and_samplers_stop(tmp_path):
    shim = tmp_path / "py"
    shim.write_text(SHIM.format(py=sys.executable))
    shim.chmod(0o755)
    case = tmp_path / "case"
    case.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "warm").write_text("")  # skips the cold-lowering step
    out = tmp_path / "out"

    proc = subprocess.run(
        ["bash", str(SCRIPT), "--case", str(case), "--chips", "2", "--groups", "0,1 2,3",
         "--reps", "2", "--iters", "1", "--cache", str(cache), "--out", str(out),
         "--python", str(shim)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr

    for rep in (1, 2):
        summary = (out / f"r{rep}" / "summary.txt").read_text()
        assert "groups=0,1 2,3" in summary
        assert "group 0,1 rc=0" in summary and "group 2,3 rc=0" in summary

    time.sleep(0.5)
    assert _procs_mentioning(str(out)) == []

"""Release gate legs that need a Tenstorrent card. CI covers the CPU side (pytest); this covers the device.

    python scripts/release_gate.py                 # every leg, exit 1 if any fails
    python scripts/release_gate.py --legs device-cavity
    python scripts/release_gate.py --break         # can-fail arm: the same legs with a known fault, must FAIL

Each leg runs `ttfluid run` on one chip and grades the fields it writes against OpenFOAM v2412, with the reference
and bar of the matching CPU test. The AICLK sampled during the run is printed beside the verdict.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ttfluid.solver.foamio import read_field  # noqa: E402

# name: (case, steps, time directory written (the step count), OpenFOAM reference, bar on max-norm relative error per field).
# Reference and bar are those of tests/test_transient.py::test_icofoam_cavity_end_time (fp32).
LEGS = {
    "device-cavity": ("cases/cavity", 100, "100", "tests/data/cavity_t0.5_v2412.npz", 5e-6),
}
# Drops the old-time value from every time derivative (docs/accuracy.md); a correct device cannot pass with it.
BREAK = ["--broken-arm", "ddt-old"]


def leg(name, broken):
    case, steps, time, ref, bar = LEGS[name]
    ref = np.load(ROOT / ref)
    with tempfile.TemporaryDirectory() as d:
        out, write = Path(d) / "runs.jsonl", Path(d) / "case"
        cmd = [sys.executable, "-m", "ttfluid", "run", str(ROOT / case), "-n", str(steps),
               "--out", str(out), "--write", str(write)]
        if broken:
            cmd += ["--", *BREAK]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(p.stdout[-3000:] + p.stderr[-3000:])
        try:
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            err = {f: np.abs(np.asarray(read_field(write / time / f)["internal"], float) - ref[f]).max()
                   / np.abs(ref[f]).max() for f in ("U", "p")}
        except (OSError, KeyError, ValueError) as e:
            return False, f"exit {p.returncode}, no result ({e})"
    clk = rows[-1].get("aiclk", "unrecorded") if rows else "unrecorded"
    ok = p.returncode == 0 and max(err.values()) <= bar
    return ok, ", ".join(f"{f} {e:.3g}" for f, e in err.items()) + f" vs OpenFOAM after {steps} steps (bar {bar:g}), AICLK {clk}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", default=",".join(LEGS), help="comma-separated leg names (default: all)")
    ap.add_argument("--break", dest="broken", action="store_true", help="run the can-fail arm")
    a = ap.parse_args()
    failed = 0
    for name in a.legs.split(","):
        ok, why = leg(name, a.broken)
        print(f"{'PASS' if ok else 'FAIL'} {name}{' (broken arm)' if a.broken else ''}: {why}", flush=True)
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

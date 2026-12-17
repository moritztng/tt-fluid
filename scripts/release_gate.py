"""Release gate legs that need a Tenstorrent card. CI covers the CPU side (pytest); this covers the device.

    python scripts/release_gate.py                 # every leg, exit 1 if any fails
    python scripts/release_gate.py --legs device-cavity
    python scripts/release_gate.py --break         # can-fail arm: the same legs with a known device fault, must FAIL

Each leg runs `ttfluid run` (device + CPU emulator, docs/accuracy.md section 2) and grades the result row's `vs_emu`.
The AICLK sampled during the run is printed beside the verdict.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# name: (case, steps, bar on vs_emu.state, max-norm relative per field). The device and the emulator share the
# instruction stream and differ only in the chip's own sqrt/div/exp, so a short laminar case stays far below 1e-3.
LEGS = {
    "device-cavity": ("cases/cavity", 20, 1e-3),
}
BREAK = ["--usolve-break", "1"]   # corrupts one velocity component's off-diagonal gather (ttfluid/resident/krylov.py)


def leg(name, broken):
    case, steps, bar = LEGS[name]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "runs.jsonl"
        cmd = [sys.executable, "-m", "ttfluid", "run", str(ROOT / case), "-n", str(steps), "--out", str(out)]
        if broken:
            cmd += ["--", *BREAK]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(p.stdout[-4000:] + p.stderr[-4000:])
        rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    if p.returncode or not rows or "vs_emu" not in rows[-1]:
        return False, f"exit {p.returncode}, {len(rows)} result rows"
    r = rows[-1]
    v = r["vs_emu"]
    worst = max(v["state"].values())
    clk = r.get("aiclk", "unrecorded")
    ok = worst <= bar and v["its_equal"]
    return ok, f"state worst {worst:.3g} (bar {bar:g}), its_equal {v['its_equal']}, " \
               f"history worst_rel {v['worst_rel']:.3g}, AICLK {clk}"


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

"""Grade the fields of a transient run against an OpenFOAM v2412 fp64 reference. One tool for device states and for
OpenFOAM or SPUMA time directories.

    python3 bench/fieldgrade.py RUN REF --bar U=1.24e-3 --bar p=9.1e-3

RUN is the final state run_mesh saves (`X_state.npz`) or a time directory (`case/0.015`); REF is a time directory.
Per field the number is max |run - ref| over the cells divided by max |ref|, and the grade is PASS if every field is
inside its bar (exit status 0 / 1). The bars are set per case before the run and are listed in docs/accuracy.md,
section 5: for the HPC cavity3D cells the reference is OpenFOAM with the pressure solved to 1e-10, and the bar is
the distance of OpenFOAM's own fixed-iteration run from it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttfluid.solver.foamio import read_field  # noqa: E402


def load(run, field):
    if str(run).endswith(".npz"):
        return np.asarray(np.load(run)[field], float)
    return np.asarray(read_field(str(Path(run) / field))["internal"], float)


def grade(run, ref, bars):
    out = {}
    for f in bars:
        b, r = load(ref, f), load(run, f)
        r = r.reshape(b.shape) if r.size == b.size else np.broadcast_to(r, b.shape)   # a uniform internalField
        out[f] = float(np.abs(r - b).max() / np.abs(b).max())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("ref")
    ap.add_argument("--bar", action="append", required=True, metavar="FIELD=BAR")
    a = ap.parse_args(argv)
    bars = {k: float(v) for k, v in (b.split("=") for b in a.bar)}
    err = grade(a.run, a.ref, bars)
    ok = all(np.isfinite(err[f]) and err[f] <= bars[f] for f in bars)
    print(" ".join("%s %.3g (bar %.3g)" % (f, err[f], bars[f]) for f in bars), "GRADE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

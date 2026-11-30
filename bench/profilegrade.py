"""Grade the time-averaged profiles of an LES run against an OpenFOAM v2412 fp64 run of the same case. An LES
trajectory in fp32 leaves the fp64 one, so the fields are not compared cell by cell: the statistics are, with their
batch error.

    python3 bench/profilegrade.py REF RUN [--mesh CASE] [--dt 1e-5]

REF is an OpenFOAM case with the cumulative fieldAverage of U (UMean, UPrime2Mean) written at 0.1, 0.15 ... 0.5 s.
RUN is another such case, or a directory of device states (`*_state.npz` from run_mesh, each a restart of the one
before) whose step count times --dt lands on those times. Batch j covers (t_{j-1}, t_j]: its means are differences
of the cumulative ones. Compared are UMean x, y and UPrime2Mean xx, yy, xy on the cells cut by the pitzDaily
tutorial's sample lines x = 0.0254 ... 0.1778 m, as z = |run - ref| / sqrt(se_run^2 + se_ref^2) with se = std of the
8 batch means / sqrt(8). Points whose combined se is under 1e-6 of the profile's maximum are dropped and counted.
PASS if the 95th percentile of z is at most 3 (exit status 0 / 1). The bar and its controls are in docs/accuracy.md,
section 5.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttfluid.solver.foamio import read_field  # noqa: E402
from ttfluid.solver.mesh import Mesh  # noqa: E402

TIMES = [0.1 + 0.05 * j for j in range(9)]
STATIONS = [0.0254, 0.0508, 0.0762, 0.1016, 0.127, 0.1524, 0.1778]
SYM = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]       # symmTensor order xx xy xz yy yz zz


def cumulative(case, dt):
    """{time: (mean U, mean U U)} at TIMES, from time directories or from device states."""
    out = {}
    states = sorted(Path(case).glob("*_state.npz"))
    for f in states:
        d = np.load(f)
        if "UMean" in d.files:
            out[round(float(np.asarray(d["steps"]).ravel()[0]) * dt, 10)] = (d["UMean"], d["UPrime2Mean"])
    for t in [] if states else TIMES:
        d = Path(case) / ("%g" % round(t, 10))
        out[round(t, 10)] = tuple(read_field(d / n)["internal"] for n in ("UMean", "UPrime2Mean"))
    missing = [t for t in TIMES if round(t, 10) not in out]
    if missing:
        sys.exit("%s: no means at t = %s" % (case, ", ".join("%g" % t for t in missing)))
    res = {}
    for t in TIMES:
        m, p = (np.asarray(x, np.float64) for x in out[round(t, 10)])
        m, p = m.reshape(-1, 3), p.reshape(-1, 6)
        res[t] = m, p + np.stack([m[:, i] * m[:, j] for i, j in SYM], 1)
    return res


def batches(case, dt):
    """(8, cells, 5): per batch UMean x, y and UPrime2Mean xx, yy, xy."""
    c = cumulative(case, dt)
    out = []
    for t0, t in zip(TIMES[:-1], TIMES[1:]):
        bm = (t * c[t][0] - t0 * c[t0][0]) / (t - t0)
        buu = (t * c[t][1] - t0 * c[t0][1]) / (t - t0)
        p2 = buu - np.stack([bm[:, i] * bm[:, j] for i, j in SYM], 1)
        out.append(np.stack([bm[:, 0], bm[:, 1], p2[:, 0], p2[:, 3], p2[:, 1]], 1))
    return np.asarray(out)


def station_cells(mesh_case):
    m = Mesh(mesh_case)
    px = m.points[:, 0]
    fmin = np.minimum.reduceat(px[m.face_points], m.face_offsets[:-1])
    fmax = np.maximum.reduceat(px[m.face_points], m.face_offsets[:-1])
    lo, hi = np.full(m.nCells, np.inf), np.full(m.nCells, -np.inf)
    for cells, n in ((m.owner, m.nFaces), (m.neighbour, m.nInternalFaces)):
        np.minimum.at(lo, cells, fmin[:n])
        np.maximum.at(hi, cells, fmax[:n])
    return [np.flatnonzero((lo <= x) & (x < hi)) for x in STATIONS]


def grade(ref, run, mesh_case, dt=1e-5):
    """(pass, z values, points dropped, largest difference of a mean velocity in m/s)."""
    a, b = batches(ref, dt), batches(run, dt)
    n = a.shape[0]
    z, dropped, worst = [], 0, 0.0
    for q in range(5):
        for c in station_cells(mesh_case):
            ma, mb = a[:, c, q].mean(0), b[:, c, q].mean(0)
            se = np.sqrt(a[:, c, q].var(0, ddof=1) / n + b[:, c, q].var(0, ddof=1) / n)
            keep = se >= 1e-6 * max(np.abs(ma).max(), np.abs(mb).max())
            dropped += int((~keep).sum())
            z.extend(np.abs(ma - mb)[keep] / se[keep])
            if q < 2:
                worst = max(worst, float(np.abs(ma - mb).max()))
    z = np.asarray(z)
    return bool(np.percentile(z, 95) <= 3.0), z, dropped, worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref")
    ap.add_argument("run")
    ap.add_argument("--mesh", help="case holding constant/polyMesh (default: REF)")
    ap.add_argument("--dt", type=float, default=1e-5, help="time step of the device states")
    a = ap.parse_args()
    ok, z, dropped, worst = grade(a.ref, a.run, a.mesh or a.ref, a.dt)
    print("points %d dropped %d | z p95 %.3g median %.3g max %.3g | largest mean-U difference %.3g m/s | bar p95 <= 3 | "
          "GRADE %s" % (z.size, dropped, np.percentile(z, 95), np.median(z), z.max(), worst, "PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)

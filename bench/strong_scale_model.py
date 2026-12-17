"""Strong-scaling model for one steady case: project device time per run to k chips from measured mesh runs.

    python3 bench/strong_scale_model.py --meas RUN.jsonl [RUN.jsonl ...] --plan PLAN [PLAN ...] [--json OUT]

RUN.jsonl is a run_mesh --phase output (last line is read). PLAN is a run_mesh jsonl or a lowering/preflight log
with a "plan {...}" line; a plan carries the partition (cells per chip) and the halo graph (cross pairs) of the
image that would run at that k, so the projection uses the real lowered partition, not an ideal one.

Each measured run splits into four costs, summed over the phased sections of the iteration loop:
  comp  = slowest core's BRISC time less its reduction and halo waits: scales with the largest chip's cell count
  red   = time in global reductions: a fixed cost plus one per mesh hop (diameter (R-1)+(C-1))
  halo  = time in halo exchange: one cost per neighbour plus one per halo row crossing into the worst chip
  other = device time outside the phased sections (init, unphased tail): held constant
Coefficients are fit by non-negative least squares over all measured runs; with fewer runs than coefficients a
cost falls back to scaling its single measurement by the geometry ratio. The iteration count is fixed by the run.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def load(path):
    """Last JSON object in a jsonl, or the last "plan {...}" line of a log."""
    txt = Path(path).read_text()
    for line in reversed(txt.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
        m = re.match(r"plan (\{.*\})$", line)
        if m:
            return dict(plan=json.loads(m.group(1)))
    raise SystemExit(f"{path}: no run record or plan line")


def geometry(plan):
    R, C = plan["mesh"]
    inc, nb = {}, {}
    for key, n in plan["cross_pairs"].items():
        a, b = (int(x) for x in key.split("->"))
        inc[b] = inc.get(b, 0) + n
        nb.setdefault(b, set()).add(a)
    return dict(K=plan["K"], mesh=[R, C], cmax=max(plan["cells_per_chip"]), diam=(R - 1) + (C - 1),
                vmax=max(inc.values(), default=0), nnb=max((len(v) for v in nb.values()), default=0))


def costs(rec):
    """Seconds over the whole run: comp, red, halo, other."""
    ph = rec["phase"]
    red = sum(p["red"]["med"] for p in ph.values())
    halo = sum(p["halo"]["med"] for p in ph.values())
    wall = sum(p["brisc"]["max"] for p in ph.values())
    dev = rec["ms_device"][-1] / 1e3
    return dict(comp=wall - red - halo, red=red, halo=halo, other=max(dev - wall, 0.0), device=dev)


# cost -> basis functions of the geometry
BASIS = dict(comp=lambda g: [1.0, g["cmax"]], red=lambda g: [1.0, g["diam"]], halo=lambda g: [g["nnb"], g["vmax"]])


def nnls(A, y):
    try:
        from scipy.optimize import nnls as _nnls
        return _nnls(A, y)[0]
    except ImportError:   # tiny active-set fallback: drop negative coefficients until none remain
        keep = list(range(A.shape[1]))
        while True:
            x = np.zeros(A.shape[1])
            x[keep] = np.linalg.lstsq(A[:, keep], y, rcond=None)[0]
            neg = [i for i in keep if x[i] < 0]
            if not neg:
                return x
            keep.remove(min(neg, key=lambda i: x[i]))


def fit(meas):
    """meas: list of (geometry, costs). Returns {cost: coefficient vector or ('ratio', g0, c0)}."""
    model = {}
    for name, f in BASIS.items():
        A = np.array([f(g) for g, _ in meas])
        y = np.array([c[name] for _, c in meas])
        if len(meas) >= A.shape[1] and np.linalg.matrix_rank(A) == A.shape[1]:
            model[name] = nnls(A, y)
        else:   # one run: scale its measurement by the last basis term (cells, hops, halo rows)
            g0, c0 = meas[-1]
            model[name] = ("ratio", f(g0)[-1], c0[name])
    model["other"] = float(np.mean([c["other"] for _, c in meas]))
    return model


def predict(model, g):
    out = {}
    for name, f in BASIS.items():
        m = model[name]
        if isinstance(m, tuple):
            out[name] = m[2] * (f(g)[-1] / m[1] if m[1] else 1.0)
        else:
            out[name] = float(np.dot(m, f(g)))
    out["other"] = model["other"]
    out["device"] = sum(out[k] for k in ("comp", "red", "halo", "other"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meas", nargs="+", required=True, help="run_mesh --phase jsonl of measured runs")
    ap.add_argument("--plan", nargs="*", default=[], help="plans (jsonl or preflight log) to project to")
    ap.add_argument("--json", help="write the table here")
    a = ap.parse_args()
    meas = []
    for p in a.meas:
        r = load(p)
        if "phase" not in r:
            raise SystemExit(f"{p}: no phase record (run with --phase)")
        meas.append((geometry(r["plan"]), costs(r)))
    model = fit(meas)
    rows = [dict(kind="measured", **g, **c) for g, c in meas]
    rows += [dict(kind="model", **g, **predict(model, g)) for g, _ in meas]
    rows += [dict(kind="model", **(g := geometry(load(p)["plan"])), **predict(model, g)) for p in a.plan]
    base = min((r for r in rows if r["kind"] == "measured"), key=lambda r: r["K"])
    print("kind      K  mesh   cmax     hops  comp s   red s  halo s  other s  device s  speedup  eff")
    for r in sorted(rows, key=lambda r: (r["K"], r["kind"])):
        sp = base["device"] / r["device"]
        r.update(speedup=sp, eff=sp * base["K"] / r["K"])
        print(f"{r['kind']:8} {r['K']:3}  {r['mesh'][0]}x{r['mesh'][1]}  {r['cmax']:8d}  {r['diam']:3}  {r['comp']:7.2f} "
              f"{r['red']:7.2f} {r['halo']:7.2f} {r['other']:8.2f} {r['device']:9.2f} {sp:7.2f}x {r['eff']:5.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(model={k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v)
                                                       for k, v in model.items()}, rows=rows), default=float, indent=1))


if __name__ == "__main__":
    main()

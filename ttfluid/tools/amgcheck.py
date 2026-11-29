"""A device run with the matched-aggregation p solver (run_mesh --amg --amg-kind matched) against the same algorithm
in float64 on the host, one SIMPLE iteration at a time.

    python -m ttfluid.tools.amgcheck CASE --mesh 1,2 --amg-shape SHAPE --states S0 S1 ...

S0, S1, ... are run_mesh states one SIMPLE iteration apart: _state.npz files of device runs or --emuonly --ref files
of the emulator ("-" as S0: the case's own 0/ fields). For every
pair the host solver (SimpleFoam, ell, float64) starts from the earlier state and runs one iteration with the device's
own p solver: the aggregates of program.amg_setup on the cores' partition, the cycle of amg.Ops, the PCG of
krylov.amg_pcg. Its fields are compared with the later state. Starting every step from the device's state keeps the
check a one-step one: after a potential-flow start two runs 1e-7 apart are 2 % apart in drag five iterations later,
whichever solver they use, so a five-iteration distance would say nothing about the solver.

Exit 1 when a field's relative L2 is over --tol or the device's p iteration count (the last row of the later state's
history) is more than --dits away from the host's. --jacobi runs the host with Jacobi PCG instead (what the distance to another
correct solver looks like); --host-shape runs the host cycle with other parameters than the device's (a check of the
check: it must fail on the iteration count).
"""
import argparse
import json
import pickle
import sys
import time

import numpy as np

from ..resident import amg, machine
from ..resident.program import amg_setup
from ..solver import linsolve
from ..solver.simple import SimpleFoam
from .pcapture import inject

T0 = time.time()
CORES = {"bh": 110, "wh": 72}


def log(*a):
    print(f"{time.time() - T0:8.1f} s", *a, flush=True)


def load(path):
    """(state, history rows) of a run_mesh _state.npz or an emulator --ref file."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            return {k: z[k] for k in z.files if k != "hist"}, json.loads(str(z["hist"])) if "hist" in z.files else []
    with open(path, "rb") as f:
        hist, st = pickle.load(f)
    return st, hist


def parse_shape(text):
    """--amg-shape as run_mesh reads it."""
    return {k: v if k in ("fine", "coarse", "l1", "ktype", "outer") else
            float(v) if k in ("a", "ca", "ac", "a1", "w", "wf", "r1", "r2") else int(v)
            for k, v in (kv.split("=") for kv in text.split(","))}


def amg_pcg(levels, shape, its):
    """krylov.amg_pcg on numpy arrays, in the dtype of x."""
    def run(A, x, b, c):
        ops = amg.Ops(levels, A.d, A.off, A.nbr, x.dtype.type, shape)
        Ax = A(x)
        nf = linsolve.norm_factor(A, x, b, Ax)
        r = b - Ax
        r0 = res = np.abs(r).sum() / nf
        it, p, rho_old = 0, 0.0, 1.0
        if c.minIter <= 0 and linsolve._converged(res, r0, c):
            its.append(0)
            return linsolve.Perf(r0, res, 0)
        while it < c.maxIter:
            w = ops.vcycle(r)
            rho = r @ w
            p = w + (rho / rho_old) * p
            q = A(p)
            alpha = rho / (p @ q)
            x += alpha * p
            r -= alpha * q
            rho_old = rho
            it += 1
            res = np.abs(r).sum() / nf
            if it >= c.minIter and linsolve._converged(res, r0, c):
                break
        its.append(it)
        return linsolve.Perf(r0, res, it)
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--mesh", default="1,1", help="chips as run_mesh --mesh R,C")
    ap.add_argument("--arch", default="bh", choices=sorted(CORES))
    ap.add_argument("--cores", type=int, help="cores a chip (default: the arch's)")
    ap.add_argument("--amg-shape", default="fine=add,k=1,a=4,coarse=sym,ck=1,ca=4,kc=8,ac=30")
    ap.add_argument("--amg-global", action="store_true", help="the device ran --amg-global (coarse levels not cut at the chips)")
    ap.add_argument("--host-shape", help="the host's cycle, when it shall differ from the device's")
    ap.add_argument("--jacobi", action="store_true", help="host p solve by Jacobi PCG")
    ap.add_argument("--fp32", action="store_true", help="host in float32, the device's precision: separates rounding from the algorithm")
    ap.add_argument("--dits", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-2)
    a = ap.parse_args()
    R, C = (int(v) for v in a.mesh.split(","))
    K, P = R * C, a.cores or CORES[a.arch]
    s = SimpleFoam(a.case, backend="ell", dtype=np.float32 if a.fp32 else np.float64, log=lambda *x: None)
    log("SimpleFoam", s.mesh.nCells, "cells,", "float32" if a.fp32 else "float64")
    its, solves = [], []
    if a.jacobi:
        def pcg(A, x, b, c):
            perf = linsolve.pcg(A, x, b, c)
            its.append(perf.iterations)
            return perf
    else:
        owner = machine.rcb(s.mesh.C, K * P, chips=K if min(R, C) == 1 else None, faces=machine.mesh_faces(s.mesh))
        log("partition", K * P, "cores")
        shape = parse_shape(a.amg_shape)
        levels = amg_setup(s.ops, owner, log=log, kind="matched", shape=shape, chip_cores=None if a.amg_global else P)
        pcg = amg_pcg(levels, parse_shape(a.host_shape) if a.host_shape else shape, its)

    def krylov(symmetric):          # the history's its<i> are the linear solves of an iteration in order
        def run(A, x, b, c):
            solves.append(symmetric)
            return (pcg if symmetric else linsolve.pbicgstab)(A, x, b, c)
        return run
    s.ops.krylov = krylov
    bad = 0
    for k, (p0, p1) in enumerate(zip(a.states, a.states[1:])):
        if p0 != "-":
            inject(s, load(p0)[0])
        del its[:], solves[:]
        s.iterate()
        host = list(its)
        worst, line = 0.0, []
        st, hist = load(p1)
        for f in s.fields():
            x, y = np.asarray(f.internal, np.float64).ravel(), np.asarray(st[f.name], np.float64).ravel()
            rel = float(np.linalg.norm(x - y) / np.linalg.norm(x))
            worst = max(worst, rel)
            line.append(f"{f.name} {rel:.3e}")
        d = int(hist[-1][f"its{solves.index(True)}"]) if hist else None
        off = d is not None and abs(d - sum(host)) > a.dits
        bad += worst > a.tol or off or not np.isfinite(worst)
        log(f"step {k + 1}: p its host {'+'.join(map(str, host))}" + (f" device {d}" if d is not None else "")
            + " | rel L2 " + ", ".join(line) + f" | worst {worst:.3e}" + (" ITS OFF" if off else ""))
    print(f"{'FAIL' if bad else 'PASS'} {len(a.states) - 1} steps against the {'float32' if a.fp32 else 'float64'} host "
          f"{'Jacobi PCG' if a.jacobi else 'matched AMG ' + (a.host_shape or a.amg_shape)}: "
          f"{bad} over tol {a.tol:g} or {a.dits} p its")
    sys.exit(int(bad > 0))


if __name__ == "__main__":
    main()

"""The OpenFOAM v2412 tutorials of the solvers tt-fluid runs, as shipped: which load, and what stops the others.

    python3 bench/tutorials.py build WORK                  # needs docker
    python3 bench/tutorials.py load WORK [--json OUT.json] [--md TABLE.md]

`build` copies the tutorials out of the opencfd/openfoam-default:2412 image into WORK/tutorials and runs each
tutorial's own Allrun there with the solver replaced by a stub, so the mesh and 0/ are what OpenFOAM's tools make of
the unmodified directory (a tutorial without an Allrun gets blockMesh, as foamRunTutorials does). `load` then opens
every tutorial with the solver the device program is traced from and records one line per tutorial:

    LOADS      the solver constructed from the directory; with the cell count
    REFUSED    the case asks for something tt-fluid does not implement: file, key, value of the first entry
    NO-MESH    the Allrun left no constant/polyMesh or no 0/ (it needs the stubbed solver's output, or a tool failed)
    CRASHES    anything else. A crash is a bug: the case must load or be refused by name

Each case is opened in its own process, so one that runs out of memory or time is a CRASHES line, not a lost table.

    python3 bench/tutorials.py grade WORK --json OUT.json  # needs docker; reads and extends OUT.json

`grade` takes the tutorials that load. In a copy of each (WORK/tight) every linear solve is set to tolerance 1e-10,
relTol 0 and the run to STEPS iterations or time steps; nothing else changes. OpenFOAM runs the copy in the image, the
float64 reference solver runs the same copy, and per solved field the number is max |ours - OpenFOAM| / max |OpenFOAM|
over the cells (a vector by its magnitude). PASS is every field inside BAR.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttfluid.solver import supported  # noqa: E402
from ttfluid.tools import tutorial_census  # noqa: E402

IMAGE = "opencfd/openfoam-default:2412"
SOLVERS = ("simpleFoam", "icoFoam", "pisoFoam", "pimpleFoam", "interFoam", "rhoSimpleFoam", "rhoPimpleFoam",
           "buoyantSimpleFoam", "buoyantPimpleFoam")
CPUS = 8      # of the host, for the whole container: some Allruns start 12 ranks
BASHRC = "source /usr/lib/openfoam/openfoam2412/etc/bashrc"
# runs in the container, /work = WORK. One root at a time; a root's log is Allrun.log beside its Allrun
BUILD = BASHRC + r"""
export PATH=/work/stub:$PATH HOME=/tmp OMPI_MCA_rmaps_base_oversubscribe=1
cd /work/tutorials
while read -r rel; do
  [ -e "$rel/.built" ] && continue
  echo "=== $rel $(date -u +%H:%M:%S)"
  if [ -x "$rel/Allrun" ]; then (cd "$rel" && timeout 3600 ./Allrun > Allrun.log 2>&1; echo "rc=$?")
  else (cd "$rel" && { [ -d 0 ] || { [ -d 0.orig ] && cp -r 0.orig 0; }; timeout 600 blockMesh > Allrun.log 2>&1; echo "rc=$? (blockMesh)"; })
  fi
  touch "$rel/.built"
done < /work/ROOTS.txt
echo "ALL-DONE $(date -u +%H:%M:%S)"
"""


STEPS, BAR = 10, 1e-6
# runs in the container: every directory of /work/RUN.txt by its own application, CPUS at a time
RUN = BASHRC + r"""
cd /work
run() { cd "$1" && timeout 7200 $(foamDictionary -entry application -value system/controlDict) > log.openfoam 2>&1; echo "$1 rc=$?"; }
export -f run
xargs -P %d -I{} bash -c 'run {}' < /work/RUN.txt
"""


def docker(work, script):
    return subprocess.run(["docker", "run", "--rm", "--cpus", str(CPUS), "--user", f"{os.getuid()}:{os.getgid()}",
                           "-v", f"{work}:/work", "--entrypoint", "/bin/bash", IMAGE, "-c", script], check=True)


def application(case):
    """controlDict's application by pattern, so a dictionary the solver's reader rejects is still listed."""
    m = re.search(r"^\s*application\s+(\w+)\s*;", tutorial_census._text(Path(case) / "system/controlDict"), re.M)
    return m.group(1) if m else "none"


def tutorials(root):
    """{relative path: application} of every tutorial of SOLVERS under root, a setups.orig tutorial once per setup."""
    out = {}
    for c in tutorial_census.find_cases(root):
        with tutorial_census._assembled(c) as d:
            app = application(d)
        if app in SOLVERS:
            out[str(c.relative_to(root))] = app
    return out


def allrun_root(root, rel):
    """The directory whose Allrun builds a tutorial: the nearest one at or above it, else the tutorial itself."""
    c = root / rel
    return next((p for p in [c, *c.parents] if root in p.parents and (p / "Allrun").exists()), c)


def build(work):
    work = Path(work).resolve()
    (work / "stub").mkdir(parents=True, exist_ok=True)
    if not (work / "tutorials").exists():
        docker(work, BASHRC + "; cp -r $FOAM_TUTORIALS /work/tutorials")
    T = work / "tutorials"
    names = tutorials(T)
    (work / "TUTORIALS.json").write_text(json.dumps(names, indent=1, sort_keys=True))
    for s in SOLVERS:
        (work / "stub" / s).write_text(f"#!/bin/sh\necho 'stub {s}: not run, bench/tutorials.py builds the mesh and 0/ only'\n")
        (work / "stub" / s).chmod(0o755)
    (work / "ROOTS.txt").write_text("".join(sorted({str(allrun_root(T, r).relative_to(T)) + "\n" for r in names})))
    docker(work, BUILD)


def built_dir(T, rel):
    """Where a tutorial's case is after its Allrun: a setup is copied to results/<setup> by the Allruns that keep
    `setups.orig`; every other tutorial is built in place."""
    c = T / rel
    if c.parent.name == "setups.orig":
        r = c.parent.parent / "results" / c.name
        return r if (r / "system/controlDict").exists() else c
    return c


def one(case):
    """Open one case as the device path does and print its record as JSON."""
    import numpy as np

    from ttfluid.solver.pimple import open_case
    case, r = Path(case), {}
    with tutorial_census._assembled(case) as d:
        app = application(d)
        try:
            if not tutorial_census._boundary(d) or not (d / "0").is_dir():
                r = {"status": "NO-MESH", "detail": "no constant/polyMesh" if (d / "0").is_dir() else "no 0/"}
            else:
                s = open_case(d, backend="ell", dtype=np.float32, log=lambda *a, **k: None)
                r = {"status": "LOADS", "cells": int(s.mesh.nCells), "detail": type(s).__name__}
        except supported.Refused as e:
            r = {"status": "REFUSED", "entries": [list(map(str, x[:3])) for x in e.entries],
                 "detail": " | ".join(map(str, e.entries[0][:3]))}
        except Exception as e:  # noqa: BLE001 - whatever the solver raises is the finding
            r = {"status": "CRASHES", "detail": f"{type(e).__name__}: {' '.join(str(e).split())[:160]}"}
    print(json.dumps(dict(r, solver=app)))


def load(work, timeout=1800):
    T = Path(work).resolve() / "tutorials"
    names, out = json.loads((T.parent / "TUTORIALS.json").read_text()), {}
    for rel, app in sorted(names.items()):
        try:
            p = subprocess.run([sys.executable, __file__, "one", str(built_dir(T, rel))], capture_output=True, text=True,
                               timeout=timeout)
            r = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else {
                "status": "CRASHES", "detail": f"exit {p.returncode}: " + " ".join(p.stderr.split())[-160:], "solver": app}
        except subprocess.TimeoutExpired:
            r = {"status": "CRASHES", "detail": f"no load in {timeout} s", "solver": app}
        out[rel] = r
        print(f"{r['status']:<8} {rel}  {r.get('cells', '')}  {r['detail']}", flush=True)
    return out


def tighten(src, dst):
    """Copy a built case to dst with every linear solve at 1e-10 and STEPS steps from its start, written in ascii."""
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("processor*", "log.*", "postProcessing"))
    f = dst / "system/fvSolution"
    text = re.sub(r"\brelTol\s+[^;{}]+;", "relTol 0;", re.sub(r"\btolerance\s+[^;{}]+;", "tolerance 1e-10;", f.read_text()))
    f.unlink()      # a link into the built tree must not be written through
    f.write_text(text)
    c = supported.control(dst)
    start, dt = (float(c[k][0]) if k in c else d for k, d in (("startTime", 0.0), ("deltaT", 1.0)))
    f = dst / "system/controlDict"
    text = f.read_text()
    f.unlink()
    f.write_text(text + f"\nendTime {start + STEPS * dt:.12g};\nwriteControl timeStep;\nwriteInterval {STEPS};\n"
                 "writeFormat ascii;\nwritePrecision 16;\npurgeWrite 0;\n")


def solve(case, out):
    """The float64 reference solver to the case's own endTime; its solved fields to out (.npz)."""
    import numpy as np

    from ttfluid.solver.pimple import PimpleFoam, open_case
    s = open_case(case, backend="ell", dtype=np.float64, log=lambda *a, **k: None)
    s.run() if isinstance(s, PimpleFoam) else s.run(write=False)
    np.savez(out, **{f.name: np.asarray(f.internal) for f in s.fields()})


def last_time(case):
    """The newest time directory of a case that is not its start."""
    times = sorted((float(d.name), d) for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[\d.eE+-]+", d.name))
    return times[-1][1] if len(times) > 1 else None


def distance(npz, ref):
    """{field: max |ours - OpenFOAM| / max |OpenFOAM|}, a vector by its magnitude."""
    import numpy as np

    from ttfluid.solver.foamio import read_field
    out = {}
    for name, a in np.load(npz).items():
        a = a.reshape(len(a), -1)
        b = np.asarray(read_field(str(Path(ref) / name))["internal"], float).reshape(-1, a.shape[1])
        b = np.broadcast_to(b, a.shape)      # a uniform internalField is one row
        out[name] = float(np.linalg.norm(a - b, axis=1).max() / np.linalg.norm(b, axis=1).max())
    return out


def grade(work, res, timeout=7200):
    """Bar a for every tutorial of res that loads: adds `vs_openfoam` {field: distance} and `grade` to its record."""
    work = Path(work).resolve()
    todo = {}
    for rel, r in sorted(res.items()):
        if r["status"] == "LOADS":
            todo[rel] = dst = work / "tight" / rel
            if not dst.exists():
                tighten(built_dir(work / "tutorials", rel), dst)
    (work / "RUN.txt").write_text("".join(f"{d.relative_to(work)}\n" for d in todo.values() if last_time(d) is None))
    docker(work, RUN % CPUS)
    for rel, d in todo.items():
        r, ref = res[rel], last_time(d)
        if ref is None:
            r["grade"] = "OPENFOAM-FAILS: " + " ".join((d / "log.openfoam").read_text(errors="replace").split())[-160:]
        else:
            p = subprocess.run([sys.executable, __file__, "solve", str(d), "--npz", str(d / "ours.npz")], capture_output=True,
                               text=True, timeout=timeout)
            if p.returncode:
                r["grade"] = "CRASHES: " + " ".join(p.stderr.split())[-160:]
            else:
                r["vs_openfoam"] = e = distance(d / "ours.npz", ref)
                r["grade"] = "PASS" if all(v <= BAR for v in e.values()) else "FAIL"      # a NaN fails
        print(f"{r['grade'][:60]:<60} {rel}  " + " ".join(f"{k} {v:.1e}" for k, v in r.get("vs_openfoam", {}).items()), flush=True)
    return res


def table(res):
    """Markdown: the count per solver, then one line per tutorial."""
    n = Counter((r["solver"], r["status"]) for r in res.values())
    kinds = ("LOADS", "REFUSED", "NO-MESH", "CRASHES")
    lines = ["| solver | tutorials | " + " | ".join(k.lower() for k in kinds) + " |", "|---|---|" + "---|" * len(kinds)]
    for s in [*(s for s in SOLVERS if any(r["solver"] == s for r in res.values())), "all"]:
        row = [sum(v for (a, k), v in n.items() if (s == "all" or a == s) and k == kind) for kind in kinds]
        lines.append(f"| {s} | {sum(row)} | " + " | ".join(map(str, row)) + " |")
    lines += ["", f"| tutorial | solver | status | cells | first entry (file, key, value) or error; from OpenFOAM after {STEPS} steps |",
              "|---|---|---|---|---|"]
    for rel, r in sorted(res.items()):
        detail = re.sub(r"\|", "/", r["detail"]) if r["status"] != "LOADS" else r.get("grade", "")
        detail += "".join(f" {k} {v:.1e}" for k, v in r.get("vs_openfoam", {}).items())
        more = f" (+{len(r['entries']) - 1} more)" if len(r.get("entries", ())) > 1 else ""
        lines.append(f"| {rel} | {r['solver']} | {r['status']} | {r.get('cells', '')} | {detail}{more} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("build", "load", "grade", "one", "solve"))
    ap.add_argument("work", help="working directory (build, load) or a case (one)")
    ap.add_argument("--json", help="write every tutorial's record here")
    ap.add_argument("--md", help="write the table here")
    ap.add_argument("--npz", help="solve: where the fields go")
    a = ap.parse_args(argv)
    if a.command == "build":
        return build(a.work)
    if a.command == "one":
        return one(a.work)
    if a.command == "solve":
        return solve(a.work, a.npz)
    res = load(a.work) if a.command == "load" else grade(a.work, json.loads(Path(a.json).read_text()))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True))
    if a.md:
        Path(a.md).write_text(table(res))
    n = sum(r["status"] == "LOADS" for r in res.values())
    print(f"\nLOADS: {n} of {len(res)}")


if __name__ == "__main__":
    main()

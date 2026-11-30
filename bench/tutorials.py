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
"""
import argparse
import json
import os
import re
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


def docker(work, script):
    return subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{work}:/work",
                           "--entrypoint", "/bin/bash", IMAGE, "-c", script], check=True)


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


def table(res):
    """Markdown: the count per solver, then one line per tutorial."""
    n = Counter((r["solver"], r["status"]) for r in res.values())
    kinds = ("LOADS", "REFUSED", "NO-MESH", "CRASHES")
    lines = ["| solver | tutorials | " + " | ".join(k.lower() for k in kinds) + " |", "|---|---|" + "---|" * len(kinds)]
    for s in [*(s for s in SOLVERS if any(r["solver"] == s for r in res.values())), "all"]:
        row = [sum(v for (a, k), v in n.items() if (s == "all" or a == s) and k == kind) for kind in kinds]
        lines.append(f"| {s} | {sum(row)} | " + " | ".join(map(str, row)) + " |")
    lines += ["", "| tutorial | solver | status | cells | first entry (file, key, value) or error |", "|---|---|---|---|---|"]
    for rel, r in sorted(res.items()):
        detail = re.sub(r"\|", "/", r["detail"]) if r["status"] != "LOADS" else ""
        more = f" (+{len(r['entries']) - 1} more)" if len(r.get("entries", ())) > 1 else ""
        lines.append(f"| {rel} | {r['solver']} | {r['status']} | {r.get('cells', '')} | {detail}{more} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("build", "load", "one"))
    ap.add_argument("work", help="working directory (build, load) or a case (one)")
    ap.add_argument("--json", help="write every tutorial's record here")
    ap.add_argument("--md", help="write the table here")
    a = ap.parse_args(argv)
    if a.command == "build":
        return build(a.work)
    if a.command == "one":
        return one(a.work)
    res = load(a.work)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True))
    if a.md:
        Path(a.md).write_text(table(res))
    n = sum(r["status"] == "LOADS" for r in res.values())
    print(f"\nLOADS: {n} of {len(res)}")


if __name__ == "__main__":
    main()

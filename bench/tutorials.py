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
    python3 bench/tutorials.py chip WORK --json OUT.json --tutorial T [--chips K]   # needs Tenstorrent chips
    python3 bench/tutorials.py arm WORK --tutorial T --edit FILE OLD NEW
    python3 bench/tutorials.py readme README.md --json OUT.json
    python3 bench/tutorials.py refusals|shares|table . --json OUT.json [CHIP.json]     # markdown to stdout

`grade` takes the tutorials that load. OpenFOAM first runs each as shipped (WORK/shipped; to endTime, or CAP
iterations or time steps if that is longer) and its end state becomes the 0/ of a second copy (WORK/tight) in which
every linear solve is set to tolerance 1e-10, relTol 0, residualControl is off and the run is STEPS steps; nothing
else changes. OpenFOAM runs
that copy serially and on two ranks, the float64 reference solver runs it too, and per solved field the number is
max |ours - OpenFOAM| / max |OpenFOAM| over the cells (a vector by its magnitude). `self` is the same distance between OpenFOAM's two runs.
PASS is every field of both inside BAR; a field of ours outside it is a FAIL when OpenFOAM reproduces itself ten
times better than BAR, and no verdict otherwise. The comparison starts from OpenFOAM's own end state because
from a uniform initial field OpenFOAM does not reproduce itself (docs/accuracy.md). `chip` runs one tutorial as shipped for STEPS steps on the device and compares it
with the float64 solver's STEPS steps of the same case: every field inside BAR_CHIP. `arm` repeats one tutorial with one
text of one dictionary changed on the solver's side only, to show the check fails on a wrong entry. `readme` writes
the counts per solver between the two marker lines of a document; `refusals` ranks the refused entries by the
tutorials each stops and `shares` counts per solver class.
"""
import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttfluid.solver import supported  # noqa: E402
from ttfluid.tools import tutorial_census  # noqa: E402

IMAGE = "opencfd/openfoam-default:2412"
SOLVERS = ("simpleFoam", "icoFoam", "pisoFoam", "pimpleFoam", "interFoam", "rhoSimpleFoam", "rhoPimpleFoam",
           "buoyantSimpleFoam", "buoyantPimpleFoam")
CPUS = min(8, os.cpu_count())      # of the host, for the whole container: some Allruns start 12 ranks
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


STEPS, BAR, BAR_CHIP, CAP = 10, 1e-6, 1e-3, 2000
OUTPUT = "writeFormat ascii;\nwritePrecision 16;\npurgeWrite 0;\n"
# runs in the container: every directory of /work/RUN.txt by its own application, CPUS at a time; a directory with a
# decomposeParDict.tut runs on its two ranks and is reconstructed
RUN = BASHRC + r"""
export HOME=/tmp OMPI_MCA_rmaps_base_oversubscribe=1
cd /work
run() {
  cd "$1" && app=$(foamDictionary -entry application -value system/controlDict) || exit
  if [ -e system/decomposeParDict.tut ]; then
    cp system/decomposeParDict.tut system/decomposeParDict
    decomposePar -force > log.decomposePar 2>&1 && timeout 7200 mpirun -np 2 $app -parallel > log.openfoam 2>&1 &&
      reconstructPar -latestTime > log.reconstructPar 2>&1
  else timeout 14400 $app > log.openfoam 2>&1; fi
  echo "$1 rc=$?"
}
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
        f = tutorial_census.features(d)
    print(json.dumps(dict(r, solver=app, model=f["model"], patches=f["patches"], fvOptions=f["fvOptions"])))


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


def _copy(src, dst):
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("processor*", "log.*", "postProcessing"))


def _rewrite(f, edit):
    text = edit(f.read_text())
    f.unlink()      # a link into the built tree must not be written through
    f.write_text(text)


def _times(case):
    c = supported.control(case)
    return [float(c[k][0]) if k in c else d for k, d in (("startTime", 0.0), ("endTime", 0.0), ("deltaT", 1.0))]


def shipped(src, dst, cap=None):
    """Copy a built case to dst as it is, but for the output format and an end at most cap (CAP) steps after its start."""
    _copy(src, dst)
    start, end, dt = _times(dst)
    cap = CAP if cap is None else cap
    cap = f"endTime {start + cap * dt:.12g};\n" if end - start > (cap + 0.5) * dt else ""
    _rewrite(dst / "system/controlDict", lambda t: t + "\n" + cap + OUTPUT)


def tighten(src, state, dst, ranks=1):
    """Copy a built case to dst with the time directory `state` as its 0/, every linear solve at 1e-10 and STEPS
    steps from there, whatever the residuals."""
    _copy(src, dst)
    shutil.rmtree(dst / "0")
    shutil.copytree(state, dst / "0", ignore=shutil.ignore_patterns("uniform"))
    edits = ((r"\btolerance\s+[^;{}]+;", "tolerance 1e-10;"), (r"\brelTol\s+[^;{}]+;", "relTol 0;"),
             (r"\bresidualControl\b", "residualControlOff"))      # a converged state would stop after one iteration
    _rewrite(dst / "system/fvSolution", lambda t: functools.reduce(lambda t, e: re.sub(*e, t), edits, t))
    dt = _times(dst)[2]
    _rewrite(dst / "system/controlDict", lambda t: t + f"\nstartFrom startTime;\nstartTime 0;\nendTime {STEPS * dt:.12g};\n"
             f"writeControl timeStep;\nwriteInterval {STEPS};\n" + OUTPUT)
    if ranks > 1:
        (dst / "system/decomposeParDict.tut").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
            f"numberOfSubdomains {ranks};\nmethod scotch;\n")


def solve(case, out, edit=None):
    """The float64 reference solver to the case's own endTime; its solved fields to out (.npz). edit = (file, old,
    new): the solver reads a copy of the case with that one text changed, the wrong entry a gate must catch."""
    import numpy as np

    from ttfluid.solver.pimple import PimpleFoam, open_case
    if edit:
        with tempfile.TemporaryDirectory() as tmp:
            _copy(case, Path(tmp) / "case")
            f = Path(tmp) / "case" / edit[0]
            assert f.read_text().count(edit[1]) == 1, f"{edit[0]} does not hold {edit[1]!r} once"
            _rewrite(f, lambda t: t.replace(edit[1], edit[2]))
            return solve(Path(tmp) / "case", out)
    s = open_case(case, backend="ell", dtype=np.float64, log=lambda *a, **k: None)
    s.run() if isinstance(s, PimpleFoam) else s.run(write=False)
    np.savez(out, **{f.name: np.asarray(f.internal) for f in s.fields()})


def last_time(case):
    """The newest time directory of a case that is not its start."""
    times = sorted((float(d.name), d) for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[\d.eE+-]+", d.name))
    return times[-1][1] if len(times) > 1 else None


def _field(run, name):
    import numpy as np

    from ttfluid.solver.foamio import read_field
    return np.load(run)[name] if str(run).endswith(".npz") else np.asarray(read_field(str(Path(run) / name))["internal"], float)


def distance(run, ref, names):
    """{field: max |run - ref| / max |ref|} over the cells, a vector by its magnitude; each side a time directory or
    the .npz of `solve`."""
    import numpy as np
    out = {}
    for name in names:
        a = _field(run, name)
        a = a.reshape(len(a), -1)
        b = np.broadcast_to(_field(ref, name).reshape(-1, a.shape[1]), a.shape)      # a uniform internalField is one row
        out[name] = float(np.linalg.norm(a - b, axis=1).max() / np.linalg.norm(b, axis=1).max())
    return out


def _openfoam(work, dirs):
    """OpenFOAM in every directory of dirs that has no result yet."""
    (work / "RUN.txt").write_text("".join(f"{d.relative_to(work)}\n" for d in dirs if last_time(d) is None))
    docker(work, RUN % CPUS)


def _why(d):
    return " ".join((d / "log.openfoam").read_text(errors="replace").split())[-160:] if (d / "log.openfoam").exists() else "no log"


def verdict(e, f):
    """PASS: every field of e (ours from OpenFOAM) and of f (OpenFOAM from itself) inside BAR. FAIL: a field of e
    outside it (a NaN too) while OpenFOAM reproduces itself to BAR / 10, so the distance is ours. Else no verdict."""
    if f and max(f.values()) <= BAR and all(v <= BAR for v in e.values()):
        return "PASS"
    return "FAIL" if f and max(f.values()) <= BAR / 10 else "OPENFOAM-DIFFERS from itself"


def records(paths):
    """The records of the JSON files, a later file's entries of a tutorial over an earlier one's (the grades and the
    chip legs are written by different runs); each graded tutorial's verdict is taken from its numbers again."""
    res = {}
    for path in paths:
        for rel, r in json.loads(Path(path).read_text()).items():
            res.setdefault(rel, {}).update(r)
    for r in res.values():
        if "vs_openfoam" in r:
            r["grade"] = verdict(r["vs_openfoam"], r.get("self"))
    return res


def grade(work, res, timeout=7200, save=lambda res: None):
    """Bar a' for every tutorial of res that loads: adds `vs_openfoam` and `self` {field: distance} and `grade`.
    save(res) is called after each tutorial, so a long run that dies keeps what it had."""
    import numpy as np
    work = Path(work).resolve()
    todo = sorted((rel for rel, r in res.items() if r["status"] == "LOADS"), key=lambda rel: (res[rel].get("cells", 0), rel))
    for rel in todo:
        if not (work / "shipped" / rel).exists():
            shipped(built_dir(work / "tutorials", rel), work / "shipped" / rel)
    _openfoam(work, [work / "shipped" / rel for rel in todo])
    tight = {}
    for rel in todo:
        state = last_time(work / "shipped" / rel)
        if state is None:
            res[rel]["grade"] = "OPENFOAM-FAILS as shipped: " + _why(work / "shipped" / rel)
            continue
        tight[rel] = [work / "tight" / rel, work / "tight2" / rel]
        for d, ranks in zip(tight[rel], (1, 2)):
            if not d.exists():
                tighten(built_dir(work / "tutorials", rel), state, d, ranks)
    _openfoam(work, [d for pair in tight.values() for d in pair])
    for rel, (d, d2) in tight.items():
        r, ref, ref2 = res[rel], last_time(d), last_time(d2)
        try:
            p = ref and subprocess.run([sys.executable, __file__, "solve", str(d), "--npz", str(d / "ours.npz")],
                                       capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            p = subprocess.CompletedProcess([], 1, "", f"no end in {timeout} s")
        if ref is None:
            r["grade"] = "OPENFOAM-FAILS from its end state: " + _why(d)
        elif p.returncode:
            r["grade"] = "CRASHES: " + " ".join(p.stderr.split())[-160:]
        else:
            names = list(np.load(d / "ours.npz"))
            r["vs_openfoam"] = e = distance(d / "ours.npz", ref, names)
            r["self"] = f = distance(ref2, ref, names) if ref2 else {}
            r["grade"] = verdict(e, f)
        print(f"{r['grade'][:50]:<50} {rel}  " + " ".join(f"{k} {v:.1e} ({r['self'].get(k, float('nan')):.0e})"
                                                          for k, v in r.get("vs_openfoam", {}).items()), flush=True)
        save(res)
    return res


def arm(work, rel, edit):
    """One tutorial's bar a' with one entry changed on the solver's side only: {field: distance}. It must fail."""
    import numpy as np
    d = Path(work).resolve() / "tight" / rel
    solve(d, d / "arm.npz", edit)
    return distance(d / "arm.npz", last_time(d), list(np.load(d / "arm.npz")))


def chip(work, rel, r, chips=1, arch="bh12", timeout=3600, nodes=None):
    """Bar b for one tutorial: STEPS steps as shipped on `chips` chips against the float64 solver. Adds `chip`
    {field: distance}, `chip_grade` and `chip_run` (chips, the clock read during the run, a digest of the fields)."""
    import numpy as np
    d = Path(work).resolve() / "chip" / rel
    if not (d / "ours.npz").exists():
        shipped(built_dir(Path(work).resolve() / "tutorials", rel), d / "case", cap=STEPS)
        solve(d / "case", d / "ours.npz")
    if not chips:        # the float64 side only, so that no chip is held for it
        return r
    out, rows = d / f"k{chips}", d / f"k{chips}.jsonl"
    shutil.rmtree(out, ignore_errors=True)
    rows.unlink(missing_ok=True)
    p = subprocess.run([sys.executable, "-m", "ttfluid", "run", str(d / "case"), "-n", str(STEPS), "--arch", arch, "--chips",
                        str(chips), "--no-check", "--out", str(rows), "--write", str(out)]
                       + (["--sysfs-nodes", nodes] if nodes else []), capture_output=True, text=True,
                       timeout=timeout, cwd=Path(__file__).resolve().parents[1])
    (d / f"k{chips}.log").write_text(p.stdout + p.stderr)
    row = json.loads(rows.read_text().splitlines()[-1]) if rows.exists() else {}
    if p.returncode or "written" not in row:
        r["chip_grade"] = f"RUN-FAILS rc {p.returncode}: " + " ".join(p.stderr.split())[-160:]
        return r
    names = list(np.load(d / "ours.npz"))
    r["chip"] = e = distance(row["written"], d / "ours.npz", names)
    r["chip_grade"] = "PASS" if all(v <= BAR_CHIP for v in e.values()) else "FAIL"
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(_field(row["written"], n)).tobytes() for n in names)).hexdigest()[:12]
    r["chip_run"] = {"chips": chips, "aiclk": [min(c["min"] for c in row["aiclk"]), max(c["max"] for c in row["aiclk"])],
                     "steps": STEPS, "digest": digest}
    return r


COLUMNS = (("tutorials", lambda r: True), ("load", lambda r: r["status"] == "LOADS"),
           ("agree with OpenFOAM", lambda r: r.get("grade") == "PASS"), ("pass on a chip", lambda r: r.get("chip_grade") == "PASS"),
           ("refused", lambda r: r["status"] == "REFUSED"), ("no mesh", lambda r: r["status"] == "NO-MESH"),
           ("crash", lambda r: r["status"] == "CRASHES"))


def summary(res):
    """Markdown: per solver, how many tutorials there are and how far each gets."""
    lines = ["| solver | " + " | ".join(c for c, _ in COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for s in [*(s for s in SOLVERS if any(r["solver"] == s for r in res.values())), "all"]:
        mine = [r for r in res.values() if s in ("all", r["solver"])]
        lines.append(f"| {s} | " + " | ".join(str(sum(map(test, mine))) for _, test in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def table(res):
    """Markdown: the summary, then one line per tutorial."""
    lines = [summary(res), f"| tutorial | solver | status | cells | first entry (file, key, value) or error; from OpenFOAM "
             f"after {STEPS} steps (OpenFOAM from itself); chip from the float64 solver |", "|---|---|---|---|---|"]
    for rel, r in sorted(res.items()):
        detail = re.sub(r"\|", "/", r["detail"]) if r["status"] != "LOADS" else r.get("grade", "")
        detail += "".join(f" {k} {v:.1e} ({r['self'].get(k, float('nan')):.0e})" for k, v in r.get("vs_openfoam", {}).items())
        if "chip_grade" in r:      # the leg's chips, the clock range read during it and the digest of its fields
            run = r.get("chip_run", {})
            detail += f"; chip {r['chip_grade']}" + "".join(f" {k} {v:.1e}" for k, v in r.get("chip", {}).items()) + (
                f" (chips {run['chips']}, aiclk {run['aiclk'][0]}-{run['aiclk'][1]}, {run['digest']})" if run else "")
        more = f" (+{len(r['entries']) - 1} more)" if len(r.get("entries", ())) > 1 else ""
        lines.append(f"| {rel} | {r['solver']} | {r['status']} | {r.get('cells', '')} | {detail}{more} |")
    return "\n".join(lines) + "\n"


def refusals(res):
    """Markdown: every refused entry by how many tutorials it stops, and how many of those it stops alone. An entry
    is its file's kind and its value (a patch name or a field name is not part of it)."""
    def kind(f):
        f = f.split("/")
        return f[0] + "/" + (f[-1] if f[0] != "0" else "<field>")
    hit, alone = {}, {}
    for rel, r in res.items():
        mine = {(kind(e[0]), e[1] if e[0].startswith("system/") else "", e[2]) for e in r.get("entries", ())}
        for e in mine:
            hit.setdefault(e, []).append(rel)
            alone[e] = alone.get(e, 0) + (len(mine) == 1)
    lines = ["| tutorials stopped | alone | file | key | value | first tutorial |", "|---|---|---|---|---|---|"]
    for e, rels in sorted(hit.items(), key=lambda x: (-len(x[1]), -alone[x[0]], x[0])):
        lines.append(f"| {len(rels)} | {alone[e]} | {e[0]} | {e[1]} | {e[2]} | {sorted(rels)[0]} |")
    return "\n".join(lines) + "\n"


def _rotating(r):
    return "MRF" in r.get("fvOptions", ()) or any(p.startswith("cyclic") for p in r.get("patches", ()))


# the solver class of each cell of the coverage board; a tutorial can be in more than one
CELLS = (("transient incompressible, laminar", lambda r: r["solver"] in ("icoFoam", "pisoFoam", "pimpleFoam") and r.get("model") == "laminar"),
         ("steady k-epsilon and laminar", lambda r: r["solver"] == "simpleFoam" and (r.get("model") == "laminar" or "psilon" in r.get("model", "") or "KE" in r.get("model", ""))),
         ("steady, every simpleFoam tutorial", lambda r: r["solver"] == "simpleFoam"),
         ("transient turbulent", lambda r: r["solver"] in ("pisoFoam", "pimpleFoam") and r.get("model") != "laminar"),
         ("rotating and periodic (MRF, cyclic)", lambda r: r["solver"] in ("simpleFoam", "pisoFoam", "pimpleFoam") and _rotating(r)),
         ("free surface", lambda r: r["solver"] == "interFoam"),
         ("compressible", lambda r: r["solver"] in ("rhoSimpleFoam", "rhoPimpleFoam")),
         ("heat", lambda r: r["solver"] in ("buoyantSimpleFoam", "buoyantPimpleFoam")),
         ("Spalart-Allmaras", lambda r: "SpalartAllmaras" in r.get("model", "")))


def shares(res):
    """Markdown: per cell of the coverage board (3 to 11), the tutorials of its solver class that pass on a chip."""
    lines = ["| cell | class | pass on a chip | agree with OpenFOAM | load | tutorials |", "|---|---|---|---|---|---|"]
    for n, (name, test) in enumerate(CELLS, 3):
        mine = [r for r in res.values() if test(r)]
        count = [sum(map(c, mine)) for c in (COLUMNS[3][1], COLUMNS[2][1], COLUMNS[1][1])]
        lines.append(f"| {n} | {name} | {count[0]} of {len(mine)} | {count[1]} | {count[2]} | {len(mine)} |")
    return "\n".join(lines) + "\n"


MARKS = ("<!-- tutorials: written by bench/tutorials.py readme -->\n", "<!-- tutorials end -->\n")


def readme(res, path):
    """Put the summary between the two marker lines of a document."""
    text = Path(path).read_text()
    a, b = text.index(MARKS[0]) + len(MARKS[0]), text.index(MARKS[1])
    Path(path).write_text(text[:a] + summary(res) + text[b:])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("build", "load", "grade", "chip", "arm", "readme", "refusals", "shares", "table", "one", "solve"))
    ap.add_argument("work", help="working directory (build, load) or a case (one)")
    ap.add_argument("--json", nargs="+", help="every tutorial's record: written to the first file, read from all")
    ap.add_argument("--md", help="write the table here")
    ap.add_argument("--npz", help="solve: where the fields go")
    ap.add_argument("--tutorial", help="arm, chip: the tutorial, as the table names it")
    ap.add_argument("--chips", type=int, default=1, help="chip: how many chips the case runs on; 0 prepares the float64 side only")
    ap.add_argument("--sysfs-nodes", help="chip: the /sys/class/tenstorrent node of each visible chip, comma list")
    ap.add_argument("--edit", nargs=3, metavar=("FILE", "OLD", "NEW"), help="arm: the one text the solver reads changed")
    a = ap.parse_args(argv)
    if a.command == "build":
        return build(a.work)
    if a.command == "one":
        return one(a.work)
    if a.command == "solve":
        return solve(a.work, a.npz)
    if a.command == "readme":
        return readme(records(a.json), a.work)
    if a.command in ("refusals", "shares", "table"):
        return print({"refusals": refusals, "shares": shares, "table": table}[a.command](records(a.json)), end="")
    if a.command == "chip":
        res = records(a.json)
        r = chip(a.work, a.tutorial, res[a.tutorial], a.chips, nodes=a.sysfs_nodes)
        Path(a.json[0]).write_text(json.dumps(res, indent=1, sort_keys=True))
        print(r.get("chip_grade", "prepared"), " ".join(f"{k} {v:.1e}" for k, v in r.get("chip", {}).items()), r.get("chip_run", ""))
        return
    if a.command == "arm":
        e = arm(a.work, a.tutorial, a.edit)
        print(" ".join(f"{k} {v:.1e}" for k, v in e.items()), "PASS" if all(v <= BAR for v in e.values()) else "FAIL")
        return
    def save(res):
        if a.json:
            Path(a.json[0]).write_text(json.dumps(res, indent=1, sort_keys=True))
    res = load(a.work) if a.command == "load" else grade(a.work, records(a.json), save=save)
    save(res)
    if a.md:
        Path(a.md).write_text(table(res))
    n = sum(r["status"] == "LOADS" for r in res.values())
    print(f"\nLOADS: {n} of {len(res)}")


if __name__ == "__main__":
    main()

"""Which OpenFOAM cases the reference solver takes as they are, and what stops the others.

    python -m ttfluid.tools.tutorial_census TUTORIALS [--json out.json] [--solver simpleFoam]

TUTORIALS is a tree of case directories (OpenFOAM's tutorials/, or one case). Every directory with a
system/controlDict is a case. A tutorial that keeps its variants in `setups.orig` is one case per setup, the files of
`common` with the setup's own over them as its Allrun assembles them, and never `common` alone. The cases of the solvers tt-fluid runs are listed one by one (`--solver` for one
solver's only); a single case is listed whatever its solver. Per case the census records what it uses (solver, turbulence model, patch types,
boundary conditions, fvOptions, schemes, mesh utilities of its Allrun) and a verdict:

    PASS              the solver of the case's application (ttfluid.solver.pimple.open_case) constructed from the
                      directory, on the backend the device program is traced from (ell, fp32)
    <kind>: <name>    the first feature the solver does not have, kinds in the order of CHECKS
    mesh: <tools>     nothing unsupported was found, but the directory has no constant/polyMesh or no 0/ yet: the
                      case's Allrun builds them with the OpenFOAM tools named
    load: <error>     nothing unsupported was found and the solver still raised: a feature this census does not know

A case is only PASS when the solver really loaded it. `unsupported` lists every unsupported feature of a case, not
just the first, so the gaps table can say how many cases one feature alone unblocks.
"""
import argparse
import contextlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from ttfluid.solver import fields, foamio, supported, turbulence

CHECKS = ("solver", "model", "patch", "bc", "fvOption", "scheme")
SOLVERS = {"simpleFoam", *supported.TRANSIENT, *supported.COMPRESSIBLE, *supported.VOF}
PATCHES = {"patch", "wall", "empty", "symmetry", "symmetryPlane", "cyclic"}
# the schemes and fvOptions are the solver's own lists, so the pattern check cannot drift from what the load accepts
DIV = {d for rank in supported.DIV.values() for d in rank}
# `<psi>` and `<k>` in the solver's lists stand for a number
_pattern = lambda names: re.compile("|".join(re.sub(r"<\w+>", lambda m: r"[-+.\dEe]+", re.escape(n)) for n in names))
GRAD = _pattern(supported.GRAD)
SNGRAD = {False: _pattern(supported.SNGRAD), True: _pattern(supported.TRANSIENT_SNGRAD)}
LAPLACIAN = {t: _pattern(f"Gauss linear {x}" for x in names)
             for t, names in ((False, supported.SNGRAD), (True, supported.TRANSIENT_SNGRAD))}
FVOPTIONS = {*supported.FVOPTIONS, "MRF"}
# fields SimpleFoam reads, by model; a boundary condition on any other file in 0/ is never constructed
FIELDS = {"laminar": ("U", "p")} | {f"{'LES' if n in turbulence.LES else 'RAS'} {n}": ("U", "p") + m.names()
                                    for n, m in turbulence.MODELS.items()}
MODELS = set(FIELDS)

PATCH_WORDS = PATCHES | {"symmetryPlane", "wedge", "cyclic", "cyclicAMI", "cyclicACMI", "cyclicSlip", "cyclicPeriodicAMI",
                         "processor", "processorCyclic", "mappedPatch", "mappedWall", "overset", "nonuniformTransformCyclic"}
MESH_TOOLS = ("blockMesh", "snappyHexMesh", "extrudeMesh", "extrude2DMesh", "mirrorMesh", "transformPoints", "topoSet",
              "createPatch", "createBaffles", "refineMesh", "refineHexMesh", "refineWallLayer", "subsetMesh",
              "mergeMeshes", "stitchMesh", "splitMeshRegions", "foamyHexMesh", "PDRblockMesh", "makeFaMesh",
              "fluentMeshToFoam", "fluent3DMeshToFoam", "gmshToFoam", "ideasUnvToFoam", "cfx4ToFoam", "star4ToFoam",
              "ansysToFoam", "polyDualMesh", "rotateMesh", "m4", "restore0Dir", "potentialFoam", "mapFields",
              "mapFieldsPar", "setFields", "setExprFields", "applyBoundaryLayer", "changeDictionary")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_TYPE = re.compile(r"\btype\s+([A-Za-z_][\w:]*)\s*;")


def _text(path):
    return _COMMENT.sub("", path.read_text(errors="replace")) if path.is_file() else ""


def _first(case, *names):
    return next((case / n for n in names if (case / n).exists()), None)


def _block(text, name):
    """Body of the first `name { ... }` in text, braces balanced."""
    m = re.search(rf"\b{name}\s*\{{", text)
    if not m:
        return ""
    depth, i = 1, m.end()
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[m.end():i - 1]


def _model(case):
    f = _first(case, "constant/turbulenceProperties", "constant/momentumTransport")
    f = f or next(iter(sorted(case.glob("constant/*/turbulenceProperties"))), None)     # multi-region: first region
    if f is None:
        return "laminar"
    try:        # the solver's reader follows #include and $macros (RASModel $RASturbModel;)
        d = foamio.read_dict(f)
        sim = d.get("simulationType", ["RAS"])[0]
        sub = d.get(sim) if isinstance(d.get(sim), dict) else d
        model = (sub.get(f"{sim}Model") or sub.get("model") or ["?"])[0]
    except Exception:  # noqa: BLE001 - a dictionary the reader rejects is still counted, by pattern
        t = _text(f)
        sim = re.search(r"\bsimulationType\s+(\w+)", t)
        sim = sim.group(1) if sim else "RAS"
        m = re.search(r"\b(?:RASModel|LESModel|model)\s+(\w+)\s*;", _block(t, sim) or t)
        model = m.group(1) if m else "?"
    return sim if sim == "laminar" else f"{sim} {model}"


def _bcs(path):
    """{boundary condition type} of one field file, through the solver's own reader when it can read the file."""
    try:
        b = foamio.read_field(path)["boundary"]
        return {e["type"] if isinstance(e["type"], str) else e["type"][0] for e in b.values() if "type" in e}
    except Exception:  # noqa: BLE001 - any file the reader rejects is still counted, by pattern
        return set(_TYPE.findall(_block(_text(path), "boundaryField")))


def _schemes(case):
    """{section: {key: scheme}} of system/fvSchemes, the scheme as its words joined by one space."""
    t, out = _text(case / "system/fvSchemes"), {}
    for sec in ("ddt", "grad", "div", "laplacian", "interpolation", "snGrad"):
        body = re.sub(r"\{[^{}]*\}", "", _block(t, sec + "Schemes"))
        d = {k: " ".join(v.split()) for k, v in re.findall(r"^\s*(\S+)\s+([^;{}]+);", body, re.M)}
        out[sec] = {k: d.get(v[1:], v) if v.startswith("$") else v for k, v in d.items()}     # div(phi,k) $turbulence;
    return out


def _div_name(scheme):
    """'bounded Gauss linearUpwind grad(U)' -> 'linearUpwind'."""
    w = [x for x in scheme.split() if x not in ("bounded", "Gauss")]
    return w[0] if w else scheme


def _fvoptions(case):
    out = set()
    for f in ("system/fvOptions", "constant/fvOptions", "system/fvConstraints", "constant/fvConstraints",
              "system/fvModels", "constant/fvModels"):
        body = _text(case / f)
        body = body[body.find("}") + 1:] if "FoamFile" in body else body
        depth = 0
        for tok in re.findall(r"[{}]|\btype\s+[\w:]+\s*;", body):     # the type of each top-level entry
            if tok in "{}":
                depth += 1 if tok == "{" else -1
            elif depth == 1:
                out.add(tok.split()[1].rstrip(";"))
    if re.search(r"\bcellZone\b", _text(case / "constant/MRFProperties")):
        out.add("MRF")
    if (case / "constant/porosityProperties").exists():
        out.add("porosity")
    if (case / "constant/dynamicMeshDict").exists():
        out.add("dynamicMesh")
    return out


def _boundary(case):
    """constant/polyMesh/boundary as text (plain or .gz), "" when the case ships no mesh."""
    try:
        return _COMMENT.sub("", foamio.raw_bytes(case / "constant/polyMesh/boundary").decode(errors="replace"))
    except FileNotFoundError:
        return ""


def _patches(case):
    if _boundary(case):
        return set(_TYPE.findall(_boundary(case)))
    out = set()
    for f in ("system/blockMeshDict", "constant/polyMesh/blockMeshDict", "system/blockMeshDict.m4",
              "system/createPatchDict", "system/createBafflesDict", "system/snappyHexMeshDict", "system/extrudeMeshDict"):
        out |= set(_TYPE.findall(_text(case / f))) & PATCH_WORDS
    if (case / "system/snappyHexMeshDict").exists():
        out.add("wall")
    return out


def _mesh_tools(case):
    t = "".join(_text(case / f) for f in ("Allrun", "Allrun.pre", "Allrun-parallel", "Allrun-serial"))
    t = re.sub(r"^\s*#.*$", "", t, flags=re.M)
    tools = [w for w in MESH_TOOLS if re.search(rf"(?<![\w.-]){w}(?![\w.-])", t)]
    if not tools and _first(case, "system/blockMeshDict", "constant/polyMesh/blockMeshDict"):
        tools = ["blockMesh"]          # foamRunTutorials: blockMesh, then the application
    return tools


def _vof(case):
    """What interFoam's own list refuses in a case's schemes, switches and phases, as `key value`."""
    try:
        return [f"{k} {v}" for f, k, v, _ in supported.vof_refusals(case)
                if f in ("system/fvSchemes", "system/fvSolution", "constant/transportProperties")]
    except Exception as e:  # noqa: BLE001 - a dictionary the reader rejects is a finding too
        return [f"unreadable: {type(e).__name__}"]


def _rho_pimple(case):
    """What rhoPimpleFoam's own list refuses in a case's switches and thermo type, as `key value`."""
    try:
        return [f"{k} {v}" for _, k, v, _ in supported.rho_pimple_refusals(case, full=True)]
    except Exception as e:  # noqa: BLE001 - a dictionary the reader rejects is a finding too
        return [f"unreadable: {type(e).__name__}"]


def features(case):
    """What a case directory uses, read from its dictionaries only."""
    case = Path(case)
    app = re.search(r"^\s*application\s+(\w+)\s*;", _text(case / "system/controlDict"), re.M)
    zero = _first(case, "0", "0.orig", "0.org", "0_orig")
    files = sorted(f for f in [*zero.iterdir(), *zero.glob("*/*")] if f.is_file()) if zero else []    # 0/<region>/T
    bcs = {str(f.relative_to(zero)): sorted(_bcs(f)) for f in files}
    north = re.search(r"\bnNonOrthogonalCorrectors\s+(\d+)", _text(case / "system/fvSolution"))
    solver = app.group(1) if app else "none"
    return {"solver": solver, "vof": _vof(case) if solver in supported.VOF else [],
            "switches": _rho_pimple(case) if solver == "rhoPimpleFoam" else [],
            "model": _model(case), "patches": sorted(_patches(case)),
            "bcs": bcs, "fvOptions": sorted(_fvoptions(case)), "schemes": _schemes(case),
            "nNonOrthogonalCorrectors": int(north.group(1)) if north else 0, "mesh_tools": _mesh_tools(case)}


def _unsupported_vof(f):
    """`unsupported` for interFoam: laminar, no fvOption, the boundary conditions of U, p_rgh and alpha, and what the
    solver's own list (supported.vof_refusals) finds in fvSchemes, fvSolution and transportProperties."""
    out = [("model", f["model"])] if f["model"] != "laminar" else []
    out += [("patch", p) for p in f["patches"] if p not in PATCHES]
    known = set(fields.REGISTRY) | {"empty"} | PATCH_WORDS
    out += [("bc", t) for t in sorted({t for name, ts in f["bcs"].items() for t in ts
                                       if re.fullmatch(r"U|p_rgh|alpha\.\w+", name) and t not in known})]
    return out + [("fvOption", o) for o in f["fvOptions"]] + [("scheme", s) for s in f["vof"]]


def unsupported(f):
    """[(kind, name)] of every feature in f the reference solver lacks, in the order of CHECKS."""
    out = []
    if f["solver"] in supported.VOF:
        return _unsupported_vof(f)
    if f["solver"] not in SOLVERS:
        out.append(("solver", f["solver"]))
    compressible = f["solver"] in supported.COMPRESSIBLE
    model = turbulence.MODELS.get(f["model"].split()[-1])
    if f["model"] not in MODELS or (compressible and model is not None and not getattr(model, "compressible", False)):
        out.append(("model", f["model"]))
    out += [("patch", p) for p in f["patches"] if p not in PATCHES]
    known = set(fields.REGISTRY) | {"empty"}
    seen = set()
    names = FIELDS.get(f["model"], ("U", "p"))
    if compressible:      # the temperature, and the turbulent thermal diffusivity's wall function with a model
        names += ("T",) + (("alphat",) if f["model"] != "laminar" else ())
    for name in names:
        ok = known | (set(turbulence.REGISTRY) if name not in ("U", "p", "T") else set())
        ok |= {"compressible::alphatWallFunction"} if name == "alphat" else set()
        seen |= {t for t in f["bcs"].get(name, ()) if t not in ok and t not in PATCH_WORDS}
    out += [("bc", t) for t in sorted(seen)]
    options = FVOPTIONS | set(supported.FVOPTIONS_COMPRESSIBLE if compressible else supported.FVOPTIONS_INCOMPRESSIBLE)
    out += [("fvOption", o) for o in f["fvOptions"] if o not in options]
    s = f["schemes"]
    ddt = s["ddt"].get("default", "steadyState")
    transient = f["solver"] in supported.TRANSIENT
    if ddt not in supported.DDT[transient]:
        out.append(("scheme", "ddt " + ddt))
    div = {_div_name(v) for k, v in s["div"].items() if re.fullmatch(r"div\(phi,(U|k|omega)\)", k) or k == "default"}
    out += [("scheme", "div " + d) for d in sorted(div - DIV - {"none"})]
    for sec, ok in (("grad", GRAD), ("laplacian", LAPLACIAN[transient]), ("snGrad", SNGRAD[transient])):
        out += [("scheme", f"{sec} {v}") for v in sorted(set(s[sec].values()) - {"none"}) if not ok.fullmatch(v)]
    if f["nNonOrthogonalCorrectors"] and transient:
        out.append(("scheme", "nNonOrthogonalCorrectors"))
    return out + [("scheme", x) for x in f.get("switches", ())]


_SETUP = {"0.orig": "0.orig", "0": "0.orig", "constant": "constant", "system": "system"}     # built 0/ = restored 0.orig


@contextlib.contextmanager
def _assembled(case):
    """The directory to read for a case. For `setups.orig/<setup>` that is what the tutorial's Allrun copies together:
    `common`, then the setup's 0.orig, constant and system files over it (links in a temporary directory)."""
    common = case.parent / "common"
    if case.parent.name != "setups.orig" or case.name == "common" or not common.is_dir():
        yield case
        return
    with tempfile.TemporaryDirectory() as tmp:
        for e in common.iterdir():
            dst = Path(tmp) / e.name
            if e.name not in _SETUP or not e.is_dir():
                dst.symlink_to(e.resolve())
                continue
            dst.mkdir()
            over = case / _SETUP[e.name]
            own_mesh = (case / "system/blockMeshDict").exists()         # then common's built mesh is not this setup's
            for f in {f.name: f for f in [*e.iterdir(), *(over.iterdir() if over.is_dir() else ())]}.values():
                if not (own_mesh and f.name == "polyMesh"):
                    (dst / f.name).symlink_to(f.resolve())
        yield Path(tmp)


def census(case):
    """One case: its features, every unsupported one, and the verdict (see the module docstring)."""
    with _assembled(Path(case)) as d:
        return _census(d)


def _census(case):
    f = features(case)
    bad = unsupported(f)
    r = dict(f, unsupported=[f"{k}: {n}" for k, n in bad])
    if bad:
        r["verdict"] = r["unsupported"][0]
    elif not _boundary(case) or not (case / "0").is_dir():
        r["verdict"] = "mesh: " + "+".join(f["mesh_tools"] or ["?"])
    else:
        from ttfluid.solver.pimple import open_case
        try:
            kw = {} if f["solver"] in supported.VOF else {"turbulence": f["model"] != "laminar"}
            open_case(case, backend="ell", dtype=np.float32, log=lambda *a, **k: None, **kw)     # as the device
            r["verdict"] = "PASS"
        except Exception as e:  # noqa: BLE001 - whatever the solver raises is the finding
            lines = str(e).split("\n")      # a refusal lists what it found under a line that names the case
            why = " ".join(" ".join(lines[1:] or lines).split())
            r["verdict"] = f"load: {type(e).__name__}: {why[:120]}"
    return r


def find_cases(root):
    """Every case under root. Below a `setups.orig` the cases are the setups beside `common`, whatever they hold."""
    root, out = Path(root), []
    for c in sorted(p.parent.parent for p in root.rglob("system/controlDict")):
        if c.parent.name != "setups.orig" or c == root:
            out.append(c)
        elif c.name == "common":
            out += sorted(s for s in c.parent.iterdir() if s.is_dir() and s != c)
    return out


def run(root):
    root = Path(root)
    return {str(c.relative_to(root)) if c != root else c.name: census(c) for c in find_cases(root)}


def usage(results):
    """Counters of cases per solver, model, patch type, boundary condition, fvOption and scheme."""
    c = {k: Counter() for k in ("solver", "model", "patch", "bc", "fvOption", "ddt", "div", "grad", "laplacian",
                                "mesh_tool")}
    for r in results.values():
        c["solver"][r["solver"]] += 1
        c["model"][r["model"]] += 1
        c["patch"].update(r["patches"])
        c["bc"].update({t for ts in r["bcs"].values() for t in ts})
        c["fvOption"].update(r["fvOptions"])
        c["mesh_tool"].update(r["mesh_tools"])
        s = r["schemes"]
        c["ddt"].update({s["ddt"].get("default", "none")})
        c["div"].update({_div_name(v) for v in s["div"].values()})
        c["grad"].update(set(s["grad"].values()))
        c["laplacian"].update(set(s["laplacian"].values()))
    return c


def gaps(results):
    """[(feature, cases it alone blocks, cases it blocks at all)] over the cases given, most unblocking first."""
    alone, any_ = Counter(), Counter()
    for r in results.values():
        any_.update(r["unsupported"])
        if len(r["unsupported"]) == 1:
            alone[r["unsupported"][0]] += 1
    return sorted(((k, alone[k], n) for k, n in any_.items()), key=lambda x: (-x[1], -x[2], x[0]))


def plan(results):
    """Greedy order to add features in: [(feature, cases it completes, cases complete so far)]. Each step takes the
    feature that completes the most of the cases given, ties to the one more cases need."""
    todo = [set(r["unsupported"]) for r in results.values()]
    done, steps = sum(not t for t in todo), []
    todo = [t for t in todo if t]
    while todo:
        need = Counter(f for t in todo for f in t)
        f = max(sorted(need), key=lambda f: (sum(t == {f} for t in todo), need[f]))
        todo = [t - {f} for t in todo]
        done += sum(not t for t in todo)
        steps.append((f, sum(not t for t in todo), done))
        todo = [t for t in todo if t]
    return steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tutorials")
    ap.add_argument("--json", help="write every case's record here")
    ap.add_argument("--solver", help="list the cases of this solver only (default: every solver tt-fluid runs)")
    a = ap.parse_args(argv)
    res = run(a.tutorials)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True))
    solvers = {a.solver} if a.solver else SOLVERS
    mine = {k: r for k, r in res.items() if r["solver"] in solvers or len(res) == 1}
    name = a.solver or "/".join(sorted(SOLVERS))
    for k, r in mine.items():
        print(f"{r['verdict']:<44} {k}")
    n = sum(r["verdict"] == "PASS" for r in mine.values())
    clean = sum(not r["unsupported"] for r in mine.values())
    print(f"\n{n} of {len(mine)} {name} cases load today ({clean} use nothing unsupported; {len(res)} cases in all)")
    print("\nfeature                                  alone  any")
    for k, one, n_any in gaps(mine):
        print(f"{k:<40} {one:>5} {n_any:>4}")
    print("\nadd in this order                        completes  total")
    for k, new, total in plan(mine):
        print(f"{k:<40} {new:>9} {total:>6}")


if __name__ == "__main__":
    main()

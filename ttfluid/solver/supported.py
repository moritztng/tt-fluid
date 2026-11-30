"""What a case's dictionaries may ask for.

A case either solves what its dictionaries state or is refused: `refusals` lists every fvSchemes, fvSolution, fvOptions
and transportProperties entry the solver would otherwise read past, each as (file, key, value, what is implemented).
It needs no mesh, so `ttfluid.tools` can ask the same question of a case directory before its mesh is built.
"""
import re
from pathlib import Path

from .foamio import read_dict

# convection schemes by the rank of the transported field; limitedLinear and linearUpwind take an argument (below)
DIV = {"vector": ("upwind", "linear", "linearUpwind", "linearUpwindV"),
       "scalar": ("upwind", "linear", "linearUpwind", "limitedLinear")}
GRAD = ("Gauss linear", "cellLimited Gauss linear 1")      # the limited one on a named field only, never as default
LAPLACIAN = ("Gauss linear corrected",)
SNGRAD = ("corrected",)
INTERPOLATION = ("linear",)
# the fields each turbulence model convects, beside U (laminar: none)
TRANSPORTED = {"kOmegaSST": ("k", "omega"), "kEpsilon": ("k", "epsilon"), "realizableKE": ("k", "epsilon"),
               "SpalartAllmaras": ("nuTilda",)}
FVOPTIONS = ("velocityDampingConstraint", "explicitPorositySource")
FVOPTION_SELECTION = {"velocityDampingConstraint": ("all",), "explicitPorositySource": ("cellZone",)}
FVOPTION_FILES = ("system/fvOptions", "constant/fvOptions", "system/fvConstraints", "constant/fvConstraints")
# controlDict function objects by what they do to a run. The solver computes the first kinds itself; the second kinds
# change the solution or end the run, so a case with one is refused; any other kind only writes output and is skipped
FUNCTIONS = ("forces", "forceCoeffs")
FUNCTIONS_REFUSED = ("setTimeStep", "setTimeStepFaRegion", "abort", "timeActivatedFileUpdate",
                     "runTimeControl", "setFlow", "limitFields")
# `coded` is compiled C++. The registry and the time hand a function object const references, so code can change the
# solution or the run only through one of these; without them it reads and writes output (occDrivAer times its steps)
CODED_WRITES = re.compile(r"lookupObjectRef|getObjectRef|getObjectPtr|const_cast|constCast|\bstopAt\b|writeAndEnd|"
                          r"setDeltaT|setEndTime")
# SIMPLE switches solutionControl reads that change the algorithm, with the only value implemented
SIMPLE = {"nNonOrthogonalCorrectors": 0, "momentumPredictor": True, "frozenFlow": False, "transonic": False}
_TRUE, _FALSE = ("yes", "true", "on", "y", "t"), ("no", "false", "off", "n", "f", "none")


class Refused(NotImplementedError):
    """The case asks for something the solver does not implement. `entries`: [(file, key, value, implemented)]."""

    def __init__(self, case, entries):
        self.entries = entries
        super().__init__(f"{case} asks for what tt-fluid does not implement:\n" + "\n".join(
            f"  {f}: {k} {v}  (implemented: {ok})" for f, k, v, ok in entries))


def _words(v):
    return " ".join(str(x) for x in (v if isinstance(v, list) else [v]))


def lookup(d, name):
    """An entry as OpenFOAM's dictionaries find it: the exact key, then the regex keys with the last one winning,
    then `default`."""
    if name in d:
        return d[name]
    hit = d.get("default")
    for k, v in d.items():
        if k != "default" and re.fullmatch(k.strip('"'), name):
            hit = v
    return hit


def active(entry):
    """False for an fvOption switched off with `active no`."""
    return _words(entry.get("active", "yes")) not in _FALSE


def fv_options(case):
    """(file, name, type, entry) of every active fvOption or fvConstraint of a case."""
    for f in FVOPTION_FILES:
        if (Path(case) / f).exists():
            for name, d in read_dict(Path(case) / f).items():
                if isinstance(d, dict) and "type" in d and active(d):
                    yield f, name, d["type"][0], d


def control(case):
    """system/controlDict. An include or a variable that does not resolve is tolerated inside a function object
    (foamio._tolerate): most of them only write output, and `function_objects` decides which may be skipped."""
    return read_dict(Path(case) / "system/controlDict", tolerant=("functions",))


def _unresolved(d):
    """Everything foamio recorded as unresolved in a dictionary and the dictionaries inside it."""
    return d.get("#unresolved", []) + [u for v in d.values() if isinstance(v, dict) for u in _unresolved(v)]


def _code(d):
    """The verbatim #{ .. #} blocks of a dictionary and the dictionaries inside it, as one text."""
    return " ".join(_code(v) if isinstance(v, dict) else " ".join(t for t in v if str(t).startswith("#{"))
                    for v in d.values())


def function_objects(control, kinds=FUNCTIONS):
    """controlDict's enabled function objects as (run, skipped, refused): `run` {name: entry} of the `kinds` the
    solver computes, `skipped` [(name, type)] it leaves out, `refused` [(key, value, implemented)]: the kinds that
    change the solve, and a kind in `kinds` with an entry that did not resolve."""
    run, skipped, refused = {}, [], []
    for name, d in (control.get("functions") or {}).items():
        if not isinstance(d, dict) or _words(d.get("enabled", "yes")) in _FALSE:
            continue
        typ = _words(d.get("type", "(no type)"))
        writes = CODED_WRITES.search(_code(d)) if typ == "coded" else None
        if typ in FUNCTIONS_REFUSED or writes:
            refused.append((f"functions {name} type", f"{typ} ({writes.group(0)})" if writes else typ,
                            "function objects that leave the solution alone"))
        elif "type" not in d and any(u.startswith("#include ") for u in _unresolved(d)):
            # the type would be in the missing file. One that comes from an OpenFOAM etc file is skipped below: none
            # of v2412's etc/caseDicts sets a kind of FUNCTIONS_REFUSED
            refused.append((f"functions {name}", "; ".join(_unresolved(d)), "an entry with its type"))
        elif typ not in kinds:
            skipped.append((name, typ))
        elif _unresolved(d):
            refused.append((f"functions {name}", "; ".join(_unresolved(d)), "an entry that resolves"))
        else:
            run[name] = d
    return run, skipped, refused


def _div(tokens, field, rank, grads):
    """None when `[bounded] Gauss <scheme> [argument]` is implemented for a field of this rank, else what is.
    linearUpwind names a gradSchemes entry by one word (`Gauss linear` names `Gauss`, which is `default`); the solver
    takes the gradient of the field itself, so the two must be the same scheme."""
    t = list(tokens or ["none"])
    t = t[1:] if t[0] == "bounded" else t
    ok = "[bounded] Gauss " + " | ".join(DIV[rank])
    if t[0] != "Gauss" or len(t) < 2 or t[1] not in DIV[rank]:
        return ok
    if t[1].startswith("linearUpwind") and (len(t) < 3 or lookup(grads, t[2]) != lookup(grads, f"grad({field})")):
        return f"{t[1]} with the gradient scheme of grad({field})"
    if t[1] == "limitedLinear" and not (len(t) == 3 and re.fullmatch(r"[0-9.eE+-]+", t[2])):
        return "limitedLinear <k>"
    return None


def refusals(case, transported=("U", "k", "omega"), turbulence=True, backend="ell"):
    """[(file, key, value, implemented)] of every dictionary entry of `case` the solver does not implement.
    `transported`: the fields with a convection term (U first); `backend`: cellLimited gradients need 'ell'."""
    case, out = Path(case), []
    S = read_dict(case / "system/fvSchemes")
    bad = lambda key, value, ok: out.append(("system/fvSchemes", key, _words(value), ok))
    for key, v in S.get("ddtSchemes", {}).items():
        if _words(v) != "steadyState":
            bad(f"ddtSchemes {key}", v, "steadyState")
    for key, v in S.get("gradSchemes", {}).items():
        w, named = _words(v), re.fullmatch(r"grad\(\w+\)", key)
        if w not in (GRAD if named else GRAD[:1]):
            bad(f"gradSchemes {key}", v, " | ".join(GRAD) if named else GRAD[0])
        elif w == GRAD[1] and backend != "ell":
            bad(f"gradSchemes {key}", v, "Gauss linear on the face backend")
    divs = S.get("divSchemes", {})
    for i, name in enumerate(transported):
        key = f"div(phi,{name})"
        ok = _div(lookup(divs, key), name, "scalar" if i else "vector", S.get("gradSchemes", {}))
        if ok:
            bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", ok)
    key = "div((nuEff*dev2(T(grad(U)))))"
    if _words(lookup(divs, key) or "") != "Gauss linear":
        bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", "Gauss linear")
    for sec, ok in (("laplacianSchemes", LAPLACIAN), ("snGradSchemes", SNGRAD), ("interpolationSchemes", INTERPOLATION)):
        for key, v in S.get(sec, {}).items():
            if _words(v) not in ok:
                bad(f"{sec} {key}", v, " | ".join(ok))
    if turbulence:
        wd = S.get("wallDist", {})
        if _words(wd.get("method", "meshWave")) != "meshWave":
            bad("wallDist method", wd["method"], "meshWave")
        if _words(wd.get("correctWalls", "true")) not in _TRUE:
            bad("wallDist correctWalls", wd["correctWalls"], "true")

    simple = read_dict(case / "system/fvSolution").get("SIMPLE", {})
    for key, want in SIMPLE.items():
        if key in simple:
            w = _words(simple[key])
            if (w not in (_TRUE if want else _FALSE)) if isinstance(want, bool) else (float(w) != want):
                out.append(("system/fvSolution", f"SIMPLE {key}", w, {True: "yes", False: "no"}.get(want, want)))

    for f, name, typ, d in fv_options(case):
        c = d.get(f"{typ}Coeffs", d)
        mode = _words(c.get("selectionMode", d.get("selectionMode", "all")))
        if typ not in FVOPTIONS:
            out.append((f, f"{name} type", typ, " | ".join(FVOPTIONS)))
        elif mode not in FVOPTION_SELECTION[typ]:
            out.append((f, f"{name} selectionMode", mode, " | ".join(FVOPTION_SELECTION[typ])))

    if (case / "system/controlDict").exists():
        out += [("system/controlDict", *r) for r in function_objects(control(case))[2]]

    tp = case / "constant/transportProperties"
    model = _words(read_dict(tp).get("transportModel", "Newtonian")) if tp.exists() else "Newtonian"
    if model != "Newtonian":
        out.append(("constant/transportProperties", "transportModel", model, "Newtonian"))
    return out


def check(case, **kw):
    """Raise Refused naming every entry `refusals` finds."""
    r = refusals(case, **kw)
    if r:
        raise Refused(case, r)

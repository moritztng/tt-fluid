"""What a case's dictionaries may ask for.

A case either solves what its dictionaries state or is refused: `refusals` lists every fvSchemes, fvSolution, fvOptions
and transportProperties entry the solver would otherwise read past, each as (file, key, value, what is implemented).
It needs no mesh, so `ttfluid.tools` can ask the same question of a case directory before its mesh is built.
"""
import re
from pathlib import Path

from .foamio import read_dict

# convection schemes by the rank of the transported field; limitedLinear and linearUpwind take an argument (below)
DIV = {"vector": ("upwind", "linear", "linearUpwind", "linearUpwindV", "limitedLinearV"),
       "scalar": ("upwind", "linear", "linearUpwind", "limitedLinear")}
GRAD = ("Gauss linear", "cellLimited Gauss linear <k>")    # the limited one (0 < k <= 1) on a named field only
# the non-orthogonal correction of a laplacian (after `Gauss linear`) and of an snGrad; <psi> in [0, 1]
SNGRAD = ("corrected", "uncorrected", "orthogonal", "limited corrected <psi>", "limited <psi>")
LAPLACIAN = tuple(f"Gauss linear {s}" for s in SNGRAD)
INTERPOLATION = ("linear",)
# the fields each turbulence model convects, beside U (laminar: none)
TRANSPORTED = {"kOmegaSST": ("k", "omega"), "kEpsilon": ("k", "epsilon"), "realizableKE": ("k", "epsilon"),
               "SpalartAllmaras": ("nuTilda",)}
FVOPTIONS = ("velocityDampingConstraint",)
FVOPTION_FILES = ("system/fvOptions", "constant/fvOptions", "system/fvConstraints", "constant/fvConstraints")
# SIMPLE switches solutionControl reads that change the algorithm, with the only value implemented
SIMPLE = {"momentumPredictor": True, "frozenFlow": False, "transonic": False}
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


def _cell_limited(words):
    """True for `cellLimited Gauss linear <k>` with 0 < k <= 1 (k = 0 divides by zero in OpenFOAM too)."""
    m = re.fullmatch(r"cellLimited Gauss linear (\S+)", words)
    try:
        return bool(m) and 0.0 < float(m.group(1)) <= 1.0
    except ValueError:
        return False


def sngrad_limit(tokens):
    """How an snGrad scheme (the words after `Gauss linear` of a laplacian scheme) treats the non-orthogonal
    correction: None for corrected, 0 for uncorrected, psi for `limited corrected psi` and its old spelling
    `limited psi` (limitedSnGrad). Raises ValueError for anything else."""
    t = [str(x) for x in tokens]
    if t in (["corrected"], ["uncorrected"], ["orthogonal"]):
        return {"corrected": None, "uncorrected": 0.0, "orthogonal": "orthogonal"}[t[0]]
    if t[:1] == ["limited"] and (len(t) == 2 or (len(t) == 3 and t[1] == "corrected")) and 0.0 <= float(t[-1]) <= 1.0:
        return float(t[-1])
    raise ValueError(" ".join(t))


def correction(schemes, field):
    """(laplacian, snGrad) correction of `field` as `sngrad_limit` gives it, from an fvSchemes dictionary: the
    laplacianSchemes entry whose last argument is the field (`laplacian(nuEff,U)`), the snGradSchemes entry
    `snGrad(field)`, else each section's default. ValueError names an entry that is not implemented, or a field with
    two different laplacian entries."""
    laps = schemes.get("laplacianSchemes", {})
    mine = {k: _words(v) for k, v in laps.items() if re.fullmatch(rf"laplacian\((.*,)?{re.escape(field)}\)", k)}
    if len(set(mine.values())) > 1:
        raise ValueError(f"laplacianSchemes: {len(mine)} different schemes for {field}")
    lap = (next(iter(mine.values())) if mine else _words(laps.get("default", "none"))).split()
    if lap[:2] != ["Gauss", "linear"] or len(lap) < 3:
        raise ValueError(" ".join(lap))
    sn = lookup(schemes.get("snGradSchemes", {}), f"snGrad({field})") or ["none"]
    return sngrad_limit(lap[2:]), sngrad_limit(sn if isinstance(sn, list) else [sn])


def _corrected(words, lap):
    """True when the words are an implemented snGrad scheme, or `Gauss linear` + one for a laplacian."""
    t = words.split()
    if lap:
        if t[:2] != ["Gauss", "linear"]:
            return False
        t = t[2:]
    try:
        sngrad_limit(t)
        return True
    except ValueError:
        return False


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
    if t[1].startswith("limitedLinear") and not (len(t) == 3 and re.fullmatch(r"[0-9.eE+-]+", t[2])):
        return f"{t[1]} <k>"
    return None


def refusals(case, transported=("U", "k", "omega"), turbulence=True, backend="ell"):
    """[(file, key, value, implemented)] of every dictionary entry of `case` the solver does not implement.
    `transported`: the fields with a convection term (U first); `backend`: cellLimited gradients need 'ell'."""
    case, out = Path(case), []
    S = read_dict(case / "system/fvSchemes")
    bad = lambda key, value, ok: out.append(("system/fvSchemes", key, _words(value), ok))
    for key, v in S.get("ddtSchemes", {}).items():
        if _words(v) not in (("steadyState", "Euler") if key == "default" else ("steadyState",)):
            bad(f"ddtSchemes {key}", v, "steadyState | Euler as default")
    for key, v in S.get("gradSchemes", {}).items():
        w, named = _words(v), re.fullmatch(r"grad\(\w+\)", key)
        limited = named and _cell_limited(w)
        if w != GRAD[0] and not limited:
            bad(f"gradSchemes {key}", v, " | ".join(GRAD) if named else GRAD[0])
        elif limited and backend != "ell":
            bad(f"gradSchemes {key}", v, "Gauss linear on the face backend")
    divs = S.get("divSchemes", {})
    for i, name in enumerate(transported):
        key = f"div(phi,{name})"
        ok = _div(lookup(divs, key), name, "scalar" if i else "vector", S.get("gradSchemes", {}))
        if ok:
            bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", ok)
        elif "limitedLinearV" in lookup(divs, key) and backend != "ell":
            bad(f"divSchemes {key}", lookup(divs, key), "another scheme on the face backend")
    key = "div((nuEff*dev2(T(grad(U)))))"
    if _words(lookup(divs, key) or "") != "Gauss linear":
        bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", "Gauss linear")
    for sec, ok in (("laplacianSchemes", LAPLACIAN), ("snGradSchemes", SNGRAD), ("interpolationSchemes", INTERPOLATION)):
        for key, v in S.get(sec, {}).items():
            if key == "default" and _words(v) == "none" and sec != "interpolationSchemes":
                continue        # every term then needs its own entry: checked per field below
            if not (_words(v) in ok if sec == "interpolationSchemes" else _corrected(_words(v), sec == "laplacianSchemes")):
                bad(f"{sec} {key}", v, " | ".join(ok))
    for name in transported + ("p",):
        try:
            correction(S, name)
        except ValueError as e:
            if str(e).startswith("laplacianSchemes:"):
                bad(f"laplacianSchemes laplacian(*,{name})", str(e).split(": ", 1)[1], "one scheme per field")
            elif str(e) == "none":      # `default none` and no entry for this field's laplacian or snGrad
                bad(f"laplacianSchemes / snGradSchemes for {name}", "none", "an entry for the field")
    if turbulence:
        wd = S.get("wallDist", {})
        if _words(wd.get("method", "meshWave")) != "meshWave":
            bad("wallDist method", wd["method"], "meshWave")
        if _words(wd.get("correctWalls", "true")) not in _TRUE:
            bad("wallDist correctWalls", wd["correctWalls"], "true")

    # relaxationFactors: only `equations` is read. A field factor (the `fields` block, or a factor written flat
    # beside it, which OpenFOAM applies to both) would be skipped, and the case would run unrelaxed.
    for key, v in read_dict(case / "system/fvSolution").get("relaxationFactors", {}).items():
        for name, f in (v.items() if key == "fields" and isinstance(v, dict) else
                        () if isinstance(v, dict) else ((key, v),)):
            if _words(f) not in ("1", "1.0"):
                where = "relaxationFactors" if key != "fields" else "relaxationFactors fields"
                out.append(("system/fvSolution", f"{where} {name}", _words(f), "equations { ... } only"))
    simple = read_dict(case / "system/fvSolution").get("SIMPLE", {})
    for key, want in SIMPLE.items():
        if key in simple and _words(simple[key]) not in (_TRUE if want else _FALSE):
            out.append(("system/fvSolution", f"SIMPLE {key}", _words(simple[key]), "yes" if want else "no"))
    n = _words(simple.get("nNonOrthogonalCorrectors", "0"))
    if not re.fullmatch(r"\d+", n):
        out.append(("system/fvSolution", "SIMPLE nNonOrthogonalCorrectors", n, "an integer >= 0"))

    for f, name, typ, d in fv_options(case):
        c = d.get(f"{typ}Coeffs", d)
        mode = _words(c.get("selectionMode", d.get("selectionMode", "all")))
        if typ not in FVOPTIONS:
            out.append((f, f"{name} type", typ, " | ".join(FVOPTIONS)))
        elif mode != "all":
            out.append((f, f"{name} selectionMode", mode, "all"))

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

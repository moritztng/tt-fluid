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
       "scalar": ("upwind", "linear", "linearUpwind", "limitedLinear"),
       "buoyant vector": ("upwind", "linear", "linearUpwind", "linearUpwindV", "limitedLinear")}
GRAD = ("Gauss linear", "cellLimited Gauss linear 1")      # the limited one on a named field only, never as default
# surface-normal gradients: every laplacianSchemes and snGradSchemes entry of a case names the same one of these.
# `orthogonal` is 1 / |d| with no correction (Mesh.orthogonal_schemes), `corrected` the over-relaxed non-orthogonal form
SNGRAD = ("corrected", "orthogonal")
# time schemes by application; the transient ones run a fixed time step and one outer corrector
TRANSIENT = ("icoFoam", "pisoFoam", "pimpleFoam")
COMPRESSIBLE = ("rhoSimpleFoam", "buoyantSimpleFoam")
BUOYANT = ("buoyantSimpleFoam",)      # these build U from the pressure equation only: momentumPredictor no
# constant/thermophysicalProperties thermoType, the values implemented per entry
THERMO = {"type": ("hePsiThermo", "heRhoThermo"), "mixture": ("pureMixture",), "transport": ("const",), "thermo": ("hConst",),
          "equationOfState": ("perfectGas",), "specie": ("specie",),
          "energy": ("sensibleInternalEnergy", "sensibleEnthalpy")}
DDT = {False: ("steadyState",), True: ("Euler", "backward")}
INTERPOLATION = ("linear",)
# the fields each turbulence model convects, beside U (laminar: none)
TRANSPORTED = {"kOmegaSST": ("k", "omega"), "kEpsilon": ("k", "epsilon"), "realizableKE": ("k", "epsilon"),
               "SpalartAllmaras": ("nuTilda",), "Smagorinsky": (), "WALE": (), "kEqn": ("k",)}
FVOPTIONS = ("velocityDampingConstraint", "explicitPorositySource")
FVOPTIONS_COMPRESSIBLE = ("limitTemperature",)
FVOPTION_SELECTION = {"velocityDampingConstraint": ("all",), "explicitPorositySource": ("cellZone",),
                      "limitTemperature": ("all",)}
FVOPTION_FILES = ("system/fvOptions", "constant/fvOptions", "system/fvConstraints", "constant/fvConstraints")
# controlDict function objects by what they do to a run. The solver computes the first kinds itself; the second kinds
# change the solution or end the run, so a case with one is refused; any other kind only writes output and is skipped
FUNCTIONS = {False: ("forces", "forceCoeffs"), True: ("forces", "forceCoeffs", "fieldAverage")}     # by transient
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


def function_objects(control):
    """controlDict's enabled function objects as (run, skipped, refused): `run` {name: entry} of the kinds the solver
    computes for this application, `skipped` [(name, type)] it leaves out, `refused` [(key, value, implemented)]:
    the kinds that change the solve, and a kind it computes with an entry that did not resolve."""
    run, skipped, refused = {}, [], []
    kinds = FUNCTIONS[_words(control.get("application", "simpleFoam")) in TRANSIENT]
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
    linearUpwind names a gradSchemes entry by one word (`Gauss linear` names `Gauss`, which is `default`), and the
    convection term takes that gradient whatever grad(field) is (`lu_limited`)."""
    t = list(tokens or ["none"])
    t = t[1:] if t[0] == "bounded" else t
    ok = "[bounded] Gauss " + " | ".join(DIV[rank])
    if t[0] != "Gauss" or len(t) < 2 or t[1] not in DIV[rank]:
        return ok
    if t[1].startswith("linearUpwind") and (len(t) < 3 or _words(lookup(grads, t[2]) or "") not in GRAD):
        return f"{t[1]} <a gradSchemes entry that is {' | '.join(GRAD)}>"
    if t[1] == "limitedLinear" and not (len(t) == 3 and re.fullmatch(r"[0-9.eE+-]+", t[2])):
        return "limitedLinear <k>"
    return None


def application(case):
    """controlDict's application; simpleFoam when the case names none."""
    f = Path(case) / "system/controlDict"
    return _words(control(case).get("application", "simpleFoam")) if f.exists() else "simpleFoam"


def sn_grad(case):
    """The surface-normal gradient scheme of a case, one of SNGRAD, or None when its laplacianSchemes and
    snGradSchemes entries do not all name the same implemented one."""
    S = read_dict(Path(case) / "system/fvSchemes")
    names = {_words(v) for v in S.get("snGradSchemes", {}).values()}
    for v in S.get("laplacianSchemes", {}).values():
        w = _words(v)
        names.add(w[len("Gauss linear "):] if w.startswith("Gauss linear ") else w)
    names = names or {"corrected"}
    return names.pop() if len(names) == 1 and names <= set(SNGRAD) else None


def lu_limited(schemes, field):
    """Whether div(phi,field)'s linearUpwind takes the cellLimited gradient; None when the term is not linearUpwind
    or names the scheme grad(field) has anyway."""
    t = [x for x in lookup(schemes.get("divSchemes", {}), f"div(phi,{field})") or [] if x != "bounded"]
    grads = schemes.get("gradSchemes", {})
    if len(t) < 3 or not t[1].startswith("linearUpwind") or lookup(grads, t[2]) == lookup(grads, f"grad({field})"):
        return None
    return _words(lookup(grads, t[2])) == GRAD[1]


def check_thermo(case, d):
    """Raise Refused for a thermoType entry that is not implemented."""
    tt = d.get("thermoType", {})
    r = [("constant/thermophysicalProperties", f"thermoType {k}", _words(tt.get(k, "(no entry)")), " | ".join(ok))
         for k, ok in THERMO.items() if _words(tt.get(k, "")) not in ok]
    if r:
        raise Refused(case, r)


def refusals(case, transported=("U", "k", "omega"), turbulence=True, backend="ell"):
    """[(file, key, value, implemented)] of every dictionary entry of `case` the solver does not implement.
    `transported`: the fields with a convection term (U first); `backend`: cellLimited gradients need 'ell'."""
    case, out = Path(case), []
    S = read_dict(case / "system/fvSchemes")
    bad = lambda key, value, ok: out.append(("system/fvSchemes", key, _words(value), ok))
    app = application(case)
    transient = app in TRANSIENT
    if app == "icoFoam":      # laminar by definition: U is the only transported field
        transported, turbulence = tuple(transported)[:1], False
    for key, v in S.get("ddtSchemes", {}).items():
        if _words(v) not in DDT[transient]:
            bad(f"ddtSchemes {key}", v, " | ".join(DDT[transient]) + f" for {app}")
    for key, v in S.get("gradSchemes", {}).items():
        w, named = _words(v), key != "default"      # grad(field), or a name a linearUpwind scheme refers to
        if w not in (GRAD if named else GRAD[:1]):
            bad(f"gradSchemes {key}", v, " | ".join(GRAD) if named else GRAD[0])
        elif w == GRAD[1] and backend != "ell":
            bad(f"gradSchemes {key}", v, "Gauss linear on the face backend")
    divs = S.get("divSchemes", {})
    for i, name in enumerate(transported):
        key = f"div(phi,{name})"
        rank = "scalar" if i else "buoyant vector" if app in BUOYANT else "vector"      # U by limitedLinear: graded in buoyantCavity
        ok = _div(lookup(divs, key), name, rank, S.get("gradSchemes", {}))
        if ok:
            bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", ok)
    compressible = app in COMPRESSIBLE
    key = "div(((rho*nuEff)*dev2(T(grad(U)))))" if compressible else "div((nuEff*dev2(T(grad(U)))))"
    if app != "icoFoam" and _words(lookup(divs, key) or "") != "Gauss linear":    # icoFoam has no stress term
        bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", "Gauss linear")
    sn = sn_grad(case)
    lap = [f"Gauss linear {x}" for x in SNGRAD]
    for sec, ok in (("laplacianSchemes", lap if sn is None else [f"Gauss linear {sn}"]),
                    ("snGradSchemes", SNGRAD if sn is None else [sn]), ("interpolationSchemes", INTERPOLATION)):
        for key, v in S.get(sec, {}).items():
            if _words(v) not in ok or (sn is None and sec != "interpolationSchemes"):
                bad(f"{sec} {key}", v, " | ".join(ok) + ("" if sn or sec == "interpolationSchemes" else
                                                          ", the same one in laplacianSchemes and snGradSchemes"))
    if turbulence:
        wd = S.get("wallDist", {})
        if _words(wd.get("method", "meshWave")) != "meshWave":
            bad("wallDist method", wd["method"], "meshWave")
        if _words(wd.get("correctWalls", "true")) not in _TRUE:
            bad("wallDist correctWalls", wd["correctWalls"], "true")

    sol = read_dict(case / "system/fvSolution")
    if transient:
        alg = sol.get("PIMPLE" if app == "pimpleFoam" else "PISO", {})
        if _words(alg.get("turbOnFinalIterOnly", "true")) not in _TRUE:
            out.append(("system/fvSolution", f"{'PIMPLE' if app == 'pimpleFoam' else 'PISO'} turbOnFinalIterOnly",
                        _words(alg["turbOnFinalIterOnly"]), "true"))
        for key, v in sol.get("relaxationFactors", {}).get("fields", {}).items():      # p.relax() is not implemented
            if float(_words(v)) != 1:
                out.append(("system/fvSolution", f"relaxationFactors fields {key}", _words(v), 1))
    simple = {} if transient else sol.get("SIMPLE", {})
    if app in BUOYANT and "momentumPredictor" not in simple:
        out.append(("system/fvSolution", "SIMPLE momentumPredictor", "(no entry: yes)", "no"))
    for key, want in SIMPLE.items():
        if key == "momentumPredictor":
            want = app not in BUOYANT
        if key in simple:
            w = _words(simple[key])
            if (w not in (_TRUE if want else _FALSE)) if isinstance(want, bool) else (float(w) != want):
                out.append(("system/fvSolution", f"SIMPLE {key}", w, {True: "yes", False: "no"}.get(want, want)))
    if compressible:      # pcEqn.H (SIMPLEC) and the density bounds of older cases are not written
        for key in ("consistent", "rhoMin", "rhoMax"):
            if key in simple and _words(simple[key]) not in _FALSE:
                out.append(("system/fvSolution", f"SIMPLE {key}", _words(simple[key]), "no entry"))

    for f, name, typ, d in fv_options(case):
        c = d.get(f"{typ}Coeffs", d)
        mode = _words(c.get("selectionMode", d.get("selectionMode", "all")))
        known = FVOPTIONS + (FVOPTIONS_COMPRESSIBLE if compressible else ())
        if typ not in known:
            out.append((f, f"{name} type", typ, " | ".join(known)))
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

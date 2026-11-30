"""What a case's dictionaries may ask for.

A case either solves what its dictionaries state or is refused: `refusals` lists every fvSchemes, fvSolution, fvOptions
and transportProperties entry the solver would otherwise read past, each as (file, key, value, what is implemented).
It needs no mesh, so `ttfluid.tools` can ask the same question of a case directory before its mesh is built.
"""
import re
from pathlib import Path

from .foamio import read_dict

# convection schemes by the rank of the transported field; limitedLinear and linearUpwind take an argument (below)
DIV = {"vector": ("upwind", "linear", "linearUpwind", "linearUpwindV", "LUST", "limitedLinearV", "filteredLinear3V"),
       "scalar": ("upwind", "linear", "linearUpwind", "limitedLinear", "filteredLinear3"),
       "energy": ("upwind", "linear", "linearUpwind", "LUST", "limitedLinear"),    # LUST on e: graded in rhoPimpleFoam LES/pitzDaily
       "buoyant vector": ("upwind", "linear", "linearUpwind", "linearUpwindV", "LUST", "limitedLinearV", "limitedLinear", "filteredLinear3V")}
GRAD = ("Gauss linear", "cellLimited Gauss linear <k>")    # 0 < k <= 1, on a named field or as the default
# the non-orthogonal correction of a laplacian (after `Gauss linear`) and of an snGrad; <psi> in [0, 1]. simpleFoam
# takes each per field; a transient case names one of TRANSIENT_SNGRAD in every entry
SNGRAD = ("corrected", "uncorrected", "orthogonal", "limited corrected <psi>", "limited <psi>")
LAPLACIAN = tuple(f"Gauss linear {s}" for s in SNGRAD)
TRANSIENT_SNGRAD = ("corrected", "orthogonal")
# time schemes by application; the transient ones run a fixed time step and one outer corrector. A steady case may
# name Euler as the default (the turbulence equations then carry 1 / deltaT)
TRANSIENT = ("icoFoam", "pisoFoam", "pimpleFoam", "rhoPimpleFoam", "buoyantPimpleFoam")
COMPRESSIBLE = ("rhoSimpleFoam", "buoyantSimpleFoam", "rhoPimpleFoam", "buoyantPimpleFoam")
# buoyantSimpleFoam builds U from the pressure equation only (momentumPredictor no); buoyantPimpleFoam takes either
BUOYANT = ("buoyantSimpleFoam", "buoyantPimpleFoam")
# constant/thermophysicalProperties thermoType, the values implemented per entry
THERMO = {"type": ("hePsiThermo", "heRhoThermo"), "mixture": ("pureMixture",), "transport": ("const", "sutherland"), "thermo": ("hConst", "eConst"),
          "equationOfState": ("perfectGas",), "specie": ("specie",),
          "energy": ("sensibleInternalEnergy", "sensibleEnthalpy")}
DDT = {False: ("steadyState", "Euler"), True: ("Euler", "backward")}
# interFoam (two phases, MULES): the schemes of each fvSchemes section and of its three convection terms, then the
# fvSolution switches under PIMPLE and under the alpha solver entry
VOF = ("interFoam",)
VOF_SCHEMES = {"ddtSchemes": ("Euler", "localEuler"), "gradSchemes": ("Gauss linear",), "interpolationSchemes": ("linear",)}
VOF_DIV = {"div(rhoPhi,U)": ("Gauss upwind", "Gauss linear", "Gauss linearUpwind grad(U)", "Gauss vanLeerV",
                             "Gauss limitedLinear <k>"),
           "div(phi,alpha)": ("Gauss vanLeer",),
           "div(phirb,alpha)": ("Gauss linear", "Gauss vanLeer", "Gauss interfaceCompression"),
           "div(((rho*nuEff)*dev2(T(grad(U)))))": ("Gauss linear",)}
# the models of interFoam, each with the turbulenceProperties `density` it is graded with (variable: the model's
# equations carry the mixture's density and rhoPhi transports them); with a model a gradient may also be cellLimited
VOF_MODELS = {"laminar": None, "kOmegaSST": "uniform", "kEpsilon": "variable"}
# key: (the value implemented, what OpenFOAM takes when the key is missing)
# under localEuler: the two alpha-driven reshapings of the time-step field (OpenFOAM runs 1 and 5 sweeps by default),
# and the alpha and PIMPLE settings graded with it (DTCHull's); key: (the value implemented, OpenFOAM's default)
VOF_LTS = {"nAlphaSpreadIter": ("0", "1"), "nAlphaSweepIter": ("0", "5"), "nOuterCorrectors": ("1", "1")}
VOF_LTS_ALPHA = {"nAlphaSubCycles": ("1", "1"), "MULESCorr": ("yes", "no")}
APPLICATIONS = ("simpleFoam",) + TRANSIENT + COMPRESSIBLE + VOF
INTERPOLATION = ("linear",)
# the fields each turbulence model convects, beside U (laminar: none)
TRANSPORTED = {"kOmegaSST": ("k", "omega"), "kEpsilon": ("k", "epsilon"), "realizableKE": ("k", "epsilon"),
               "SpalartAllmaras": ("nuTilda",), "Smagorinsky": (), "WALE": (), "kEqn": ("k",), "dynamicKEqn": ("k",),
               "SpalartAllmarasDDES": ("nuTilda",), "kOmegaSSTDDES": ("k", "omega")}
FVOPTIONS = ("velocityDampingConstraint", "explicitPorositySource")
FVOPTIONS_COMPRESSIBLE = ("limitTemperature",)
FVOPTIONS_INCOMPRESSIBLE = ("meanVelocityForce",)
# pisoFoam and pimpleFoam take no porosity; icoFoam has no fvOptions, OpenFOAM runs it without reading the file
FVOPTIONS_TRANSIENT = {"icoFoam": ()}
FVOPTION_SELECTION = {"velocityDampingConstraint": ("all",), "explicitPorositySource": ("cellZone",),
                      "limitTemperature": ("all",), "meanVelocityForce": ("all", "cellZone")}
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


def schemes(case):
    """system/fvSchemes as the solver reads it. `fusedGauss` (v2412) is `Gauss` computed in one face loop: the same
    gradient, divergence and laplacian, so it is read as `Gauss`."""
    gauss = lambda v: ({k: gauss(x) for k, x in v.items()} if isinstance(v, dict) else
                       ["Gauss" if x == "fusedGauss" else x for x in v] if isinstance(v, list) else v)
    return gauss(read_dict(Path(case) / "system/fvSchemes"))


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


def _abort_file(case, name, d):
    """The file an `abort` function object watches (abort.C read: `file`, else <case>/<name>)."""
    f = _words(d.get("file", f"<case>/{name}")).strip('"')
    return Path(re.sub(r"<case>|\$\{?FOAM_CASE\}?", str(case), f))


def function_objects(control, case=None):
    """controlDict's enabled function objects as (run, skipped, refused): `run` {name: entry} of the kinds the solver
    computes for this application, `skipped` [(name, type)] it leaves out, `refused` [(key, value, implemented)]:
    the kinds that change the solve, and a kind it computes with an entry that did not resolve. `abort` ends a run
    only once its file exists, so with the case directory given it is skipped while there is none."""
    run, skipped, refused = {}, [], []
    kinds = FUNCTIONS[_words(control.get("application", "simpleFoam")) in TRANSIENT + VOF]
    for name, d in (control.get("functions") or {}).items():
        if not isinstance(d, dict) or _words(d.get("enabled", "yes")) in _FALSE:
            continue
        typ = _words(d.get("type", "(no type)"))
        writes = CODED_WRITES.search(_code(d)) if typ == "coded" else None
        if typ == "abort" and case is not None and not _unresolved(d) and not _abort_file(case, name, d).exists():
            skipped.append((name, typ))
        elif typ in FUNCTIONS_REFUSED or writes:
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
    if t[1] in ("linearUpwind", "linearUpwindV", "LUST") and len(t) >= 3 and lookup(grads, t[2]) != lookup(grads, f"grad({field})"):
        # a gradient of its own (`lu_limited`): linearUpwind takes Gauss linear or a cellLimited one, LUST none
        w = _words(lookup(grads, t[2]) or "")
        if t[1] == "LUST" or not (w == GRAD[0] or _cell_limited(w)):
            return f"{t[1]} with the gradient scheme of grad({field})" + ("" if t[1] == "LUST" else f", or one that is {' | '.join(GRAD)}")
    elif t[1] in ("linearUpwind", "linearUpwindV", "LUST") and len(t) < 3:
        return f"{t[1]} with the gradient scheme of grad({field})"
    if t[1].startswith("limitedLinear") and not (len(t) == 3 and re.fullmatch(r"[0-9.eE+-]+", t[2])):
        return f"{t[1]} <k>"
    if t[1].startswith("filteredLinear3") and not (len(t) == 3 and _number(t[2]) and 0.0 <= float(t[2]) <= 1.0):
        return f"{t[1]} <k> (0 <= k <= 1)"
    return None


def application(case):
    """controlDict's application; simpleFoam when the case names none."""
    f = Path(case) / "system/controlDict"
    return _words(control(case).get("application", "simpleFoam")) if f.exists() else "simpleFoam"


def sn_grad(case):
    """The surface-normal gradient scheme of a case, one of TRANSIENT_SNGRAD, or None when its laplacianSchemes and
    snGradSchemes entries do not all name the same implemented one."""
    S = schemes(case)
    named = lambda sec: [w for w in map(_words, S.get(sec, {}).values()) if w != "none"]    # `default none`: per term
    names = set(named("snGradSchemes"))
    for w in named("laplacianSchemes"):
        names.add(w[len("Gauss linear "):] if w.startswith("Gauss linear ") else w)
    names = names or {"corrected"}
    return names.pop() if len(names) == 1 and names <= set(TRANSIENT_SNGRAD) else None


def lu_limited(schemes, field):
    """The k of the cellLimited gradient div(phi,field)'s linearUpwind takes (0.0: Gauss linear); None when the
    term is not linearUpwind or names the scheme grad(field) has anyway."""
    t = [x for x in lookup(schemes.get("divSchemes", {}), f"div(phi,{field})") or [] if x != "bounded"]
    grads = schemes.get("gradSchemes", {})
    if len(t) < 3 or not t[1].startswith("linearUpwind") or lookup(grads, t[2]) == lookup(grads, f"grad({field})"):
        return None
    w = _words(lookup(grads, t[2]))
    return float(w.split()[-1]) if _cell_limited(w) else 0.0


def check_thermo(case, d):
    """Raise Refused for a thermoType entry that is not implemented."""
    tt = d.get("thermoType", {})
    r = [("constant/thermophysicalProperties", f"thermoType {k}", _words(tt.get(k, "(no entry)")), " | ".join(ok))
         for k, ok in THERMO.items() if _words(tt.get(k, "")) not in ok]
    if r:
        raise Refused(case, r)


def _same(value, want):
    """True when a dictionary value is `want`, a switch in any of OpenFOAM's spellings or a number."""
    return value in (_TRUE if want == "yes" else _FALSE if want == "no" else (want,))


def start_time(case, named=False):
    """The fields are read from 0/ and the mesh from constant/polyMesh: a case that states another start (startTime
    0.5, or latestTime beside a later time directory) is refused. `named`: the solver reads the start directory its
    caller names (interFoam), so a startTime with its own directory is not refused."""
    c = control(case)
    start, mode = _words(c.get("startTime", "0")), _words(c.get("startFrom", "startTime"))
    if mode == "startTime" and float(start) != 0.0 and not (named and (Path(case) / start).is_dir()):
        return [("system/controlDict", "startTime", start, "0 (the fields are read from 0/)")]
    later = [d.name for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[\d.eE+-]+", d.name) and float(d.name) > 0]
    if mode == "latestTime" and later:
        return [("system/controlDict", "startFrom", f"latestTime with {max(later, key=float)}/", "a start from 0/")]
    return []


def saved_state(case):
    """A 0/ that OpenFOAM wrote during a run holds uniform/time with the step count. Under ddtSchemes backward
    OpenFOAM then takes its first step as a backward one, from the old-time files (U_0, phi_0) or without them from
    the start values. The solvers here start backward with an Euler step, as OpenFOAM does at time index 0 (the
    old-time files alone change nothing there), so such a start is refused."""
    f = Path(case) / "0/uniform/time"
    if not f.exists() or _words(schemes(case).get("ddtSchemes", {}).get("default", "")) != "backward":
        return []
    index = _words(read_dict(f).get("index", "0"))
    return [] if index == "0" else [("0/uniform/time", "index", index, "0, or a 0/ without uniform/time: "
                                     "backward does not start from the level before the old one")]


def moving_mesh(case):
    """The refusal of a constant/dynamicMeshDict that asks for anything but a static mesh: no solver here moves or
    refines its mesh."""
    f = Path(case) / "constant/dynamicMeshDict"
    kind = _words(read_dict(f).get("dynamicFvMesh", "(no entry)")) if f.exists() else "staticFvMesh"
    return [] if kind == "staticFvMesh" else [("constant/dynamicMeshDict", "dynamicFvMesh", kind, "staticFvMesh, or no such file")]


def _number(s):
    try:
        return float(s) == float(s)
    except ValueError:
        return False


WAVE_MODELS = ("StokesI", "StokesII", "StokesV", "Boussinesq", "Grimshaw", "McCowan", "cnoidal", "streamFunction", "irregularMultiDirectional",
               "shallowWaterAbsorption")       # ttfluid/solver/waves.py MODELS


def vof_refusals(case):
    """`refusals` for interFoam: two Newtonian phases on a fixed mesh, laminar or with a model of VOF_MODELS, with
    the schemes of VOF_*."""
    from .simple import turbulence_model
    case, out = Path(case), []
    S, sol = schemes(case), read_dict(case / "system/fvSolution")
    turb = turbulence_model(case)
    for sec, ok in VOF_SCHEMES.items():
        out += [("system/fvSchemes", f"{sec} {k}", _words(v), " | ".join(ok)) for k, v in S.get(sec, {}).items()
                if _words(v) not in ok and not (sec == "gradSchemes" and turb != "laminar" and _cell_limited(_words(v)))]
    for sec, ok in (("laplacianSchemes", LAPLACIAN), ("snGradSchemes", SNGRAD)):       # each per field, as simpleFoam
        out += [("system/fvSchemes", f"{sec} {k}", _words(v), " | ".join(ok)) for k, v in S.get(sec, {}).items()
                if not _corrected(_words(v), sec == "laplacianSchemes")]
    for key, ok in VOF_DIV.items():
        v = _words(lookup(S.get("divSchemes", {}), key) or "(no entry)")
        if v not in ok and not (v.rsplit(" ", 1)[0] + " <k>" in ok and _number(v.rsplit(" ", 1)[1])):
            out.append(("system/fvSchemes", f"divSchemes {key}", v, " | ".join(ok)))
    tp = read_dict(case / "constant/transportProperties")
    phases = [x for x in tp.get("phases", []) if x not in ("(", ")")]
    if len(phases) != 2:
        out.append(("constant/transportProperties", "phases", _words(tp.get("phases", "(no entry)")), "two phases"))
    for ph in phases:
        model = _words(tp.get(ph, {}).get("transportModel", "Newtonian"))
        if model != "Newtonian":
            out.append(("constant/transportProperties", f"{ph} transportModel", model, "Newtonian"))
    alpha = lookup(sol.get("solvers", {}), f"alpha.{phases[0]}") if phases else None
    if _words(S.get("ddtSchemes", {}).get("default", "")) == "localEuler":
        for sec, d, wants in (("PIMPLE", sol.get("PIMPLE", {}), VOF_LTS), ("solvers alpha", alpha or {}, VOF_LTS_ALPHA)):
            out += [("system/fvSolution", f"{sec} {k}", v, f"{want} (with localEuler)") for k, (want, default) in wants.items()
                    for v in [_words(d.get(k, default))] if not _same(v, want)]
    for name, f in sol.get("relaxationFactors", {}).get("fields", {}).items():
        if float(_words(f)) != 1:
            out.append(("system/fvSolution", f"relaxationFactors fields {name}", _words(f), 1))
    if turb not in VOF_MODELS:
        out.append(("constant/turbulenceProperties", "turbulence model", turb, " | ".join(VOF_MODELS)))
    tp = case / "constant/turbulenceProperties"
    density = _words(read_dict(tp).get("density", "uniform")) if tp.exists() else "uniform"
    if VOF_MODELS.get(turb) not in (None, density):
        out.append(("constant/turbulenceProperties", "density", density, f"{VOF_MODELS[turb]} with {turb}"))
    flux = "rhoPhi" if density == "variable" else "phi"
    for f in TRANSPORTED.get(turb, ()) if turb in VOF_MODELS else ():
        v = lookup(S.get("divSchemes", {}), f"div({flux},{f})")
        bad = _div(v, f, "scalar", S.get("gradSchemes", {}))
        if bad:
            out.append(("system/fvSchemes", f"divSchemes div({flux},{f})", _words(v or "(no entry)"), bad))
    out += start_time(case, named=True) + saved_state(case) + moving_mesh(case) + [(f, "(the file)", what, "a case without it") for f, what in (
        ("constant/MRFProperties", "a rotating zone"), ("constant/porosityProperties", "a porous zone")) if (case / f).exists()]
    out += [(f, f"{name} type", typ, "no fvOption with interFoam") for f, name, typ, _ in fv_options(case)]
    if (case / "constant/waveProperties").exists():       # read only by waveVelocity / waveAlpha patches, one model per patch
        for name, d in read_dict(case / "constant/waveProperties").items():
            if isinstance(d, dict) and "waveModel" in d:
                out += [("constant/waveProperties", f"{name} {k}", _words(d.get(k, "(no entry)")), " | ".join(ok))
                        for k, ok in (("waveModel", WAVE_MODELS), ("nPaddle", ("1",))) if _words(d.get(k, "")) not in ok]
    return out + [("system/controlDict", *r) for r in function_objects(control(case), case)[2]]


RHO_PIMPLE = {"transonic": ("no", "no")}


def rho_pimple_refusals(case, full=False):
    """What rhoPimpleFoam's solver refuses at construction, read from the dictionaries: the PIMPLE switches of
    RHO_PIMPLE, an outerCorrectorResidualControl, a stored density (heRhoThermo) and adjustTimeStep.
    `full` adds what `refusals` and `check_thermo` name themselves (the time scheme, the energy's convection scheme
    and the thermo model), for the tutorial census, which reads this list alone."""
    case = Path(case)
    alg = read_dict(case / "system/fvSolution").get("PIMPLE", {})
    out = [("system/fvSolution", f"PIMPLE {k}", v, want) for k, (want, default) in RHO_PIMPLE.items()
           for v in [_words(alg.get(k, default))] if not _same(v, want)]
    out += [("system/fvSolution", f"PIMPLE {k}", "(set)", "no entry") for k in
            ("outerCorrectorResidualControl",) if k in alg]
    tt = read_dict(case / "constant/thermophysicalProperties").get("thermoType", {})
    if _words(tt.get("type", "hePsiThermo")) != "hePsiThermo":
        out.append(("constant/thermophysicalProperties", "thermoType type", _words(tt["type"]), "hePsiThermo"))
    if _words(control(case).get("adjustTimeStep", "no")) in _TRUE:
        out.append(("system/controlDict", "adjustTimeStep", "yes", "no"))
    if full:
        S = read_dict(case / "system/fvSchemes")
        ddt = _words(S.get("ddtSchemes", {}).get("default", "Euler"))
        if ddt not in ("Euler", "backward"):
            out.append(("system/fvSchemes", "ddtSchemes default", ddt, "Euler | backward"))
        he = "e" if _words(tt.get("energy", "")) == "sensibleInternalEnergy" else "h"
        words = _words(lookup(S.get("divSchemes", {}), f"div(phi,{he})") or "").replace("bounded ", "").split()
        if len(words) > 1 and words[1] not in DIV["energy"]:
            out.append(("system/fvSchemes", f"divSchemes div(phi,{he})", words[1], " | ".join(DIV["energy"])))
        out += [("constant/thermophysicalProperties", f"thermoType {k}", _words(tt.get(k, "")), " | ".join(ok))
                for k, ok in THERMO.items() if k != "type" and _words(tt.get(k, "")) not in ok]
    return out


def refusals(case, transported=("U", "k", "omega"), turbulence=True, backend="ell"):
    """[(file, key, value, implemented)] of every dictionary entry of `case` the solver does not implement.
    `transported`: the fields with a convection term (U first); `backend`: cellLimited gradients need 'ell'."""
    case, out = Path(case), []
    S = schemes(case)
    bad = lambda key, value, ok: out.append(("system/fvSchemes", key, _words(value), ok))
    app = application(case)
    if app not in APPLICATIONS:      # any other solver's equations are not the ones solved here
        return [("system/controlDict", "application", app, " | ".join(APPLICATIONS))]
    if app in VOF:
        return vof_refusals(case)
    transient = app in TRANSIENT
    # rhoPimpleFoam takes the old levels of a saved state itself (rho_pimple.py)
    out += start_time(case) + (saved_state(case) if app != "rhoPimpleFoam" else []) + moving_mesh(case)
    if app == "icoFoam":      # laminar by definition: U is the only transported field
        transported, turbulence = tuple(transported)[:1], False
    for key, v in S.get("ddtSchemes", {}).items():
        if _words(v) not in (DDT[transient] if transient or key == "default" else DDT[False][:1]):
            bad(f"ddtSchemes {key}", v, " | ".join(DDT[transient]) + f" for {app}" if transient else "steadyState | Euler as default")
    # the compressible solvers write no other rho / deltaT term; backward is graded in rhoPimpleFoam alone
    ddt = ("Euler", "backward") if app == "rhoPimpleFoam" else ("Euler",) if transient else ("steadyState",)
    if app in COMPRESSIBLE and _words(S.get("ddtSchemes", {}).get("default", "steadyState")) not in ddt:
        bad("ddtSchemes default", S["ddtSchemes"]["default"], f"{' | '.join(ddt)} for {app}")
    for key, v in S.get("gradSchemes", {}).items():
        w, limited = _words(v), _cell_limited(_words(v))    # under any key: one that is no field's is only a name
        if w != GRAD[0] and not limited:
            bad(f"gradSchemes {key}", v, " | ".join(GRAD))
        elif limited and backend != "ell":
            bad(f"gradSchemes {key}", v, "Gauss linear on the face backend")
    divs = S.get("divSchemes", {})
    for i, name in enumerate(transported):
        key = f"div(phi,{name})"
        rank = "energy" if name in ("e", "h") else "scalar" if i else "buoyant vector" if app in BUOYANT else "vector"      # U by limitedLinear: graded in buoyantCavity
        ok = _div(lookup(divs, key), name, rank, S.get("gradSchemes", {}))
        if ok:
            bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", ok)
        elif "limitedLinearV" in lookup(divs, key) and backend != "ell":
            bad(f"divSchemes {key}", lookup(divs, key), "another scheme on the face backend")
    compressible = app in COMPRESSIBLE
    key = "div(((rho*nuEff)*dev2(T(grad(U)))))" if compressible else "div((nuEff*dev2(T(grad(U)))))"
    if app != "icoFoam" and _words(lookup(divs, key) or "") != "Gauss linear":    # icoFoam has no stress term
        bad(f"divSchemes {key}", lookup(divs, key) or "(no entry)", "Gauss linear")
    if transient:
        sn = sn_grad(case)
        lap = [f"Gauss linear {x}" for x in TRANSIENT_SNGRAD]
        for sec, ok in (("laplacianSchemes", lap if sn is None else [f"Gauss linear {sn}"]),
                        ("snGradSchemes", TRANSIENT_SNGRAD if sn is None else [sn]), ("interpolationSchemes", INTERPOLATION)):
            for key, v in S.get(sec, {}).items():
                if key == "default" and _words(v) == "none" and sec != "interpolationSchemes":
                    continue        # every term then needs its own entry: checked per field below
                if _words(v) not in ok or (sn is None and sec != "interpolationSchemes"):
                    bad(f"{sec} {key}", v, " | ".join(ok) + ("" if sn or sec == "interpolationSchemes" else
                                                              ", the same one in laplacianSchemes and snGradSchemes"))
    else:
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
            if str(e).startswith("laplacianSchemes:") and not transient:    # a transient case names one scheme throughout
                bad(f"laplacianSchemes laplacian(*,{name})", str(e).split(": ", 1)[1], "one scheme per field")
            elif str(e) == "none":      # `default none` and no entry for this field's laplacian or snGrad
                bad(f"laplacianSchemes / snGradSchemes for {name}", "none", "an entry for the field")
    if turbulence:
        wd = S.get("wallDist", {})
        if _words(wd.get("method", "meshWave")) != "meshWave":
            bad("wallDist method", wd["method"], "meshWave")
        if _words(wd.get("correctWalls", "true")) not in _TRUE:
            bad("wallDist correctWalls", wd["correctWalls"], "true")

    sol = read_dict(case / "system/fvSolution")
    if transient:
        section = "PISO" if app in ("icoFoam", "pisoFoam") else "PIMPLE"
        alg = sol.get(section, {})
        if app == "rhoPimpleFoam":
            out += rho_pimple_refusals(case)
        # pimpleFoam and rhoPimpleFoam correct the model in every outer corrector, PISO ignores the key
        if (section == "PIMPLE" and app not in ("pimpleFoam", "rhoPimpleFoam")
                and _words(alg.get("turbOnFinalIterOnly", "true")) not in _TRUE):
            out.append(("system/fvSolution", f"{section} turbOnFinalIterOnly",
                        _words(alg["turbOnFinalIterOnly"]), "true"))
    # relaxationFactors: the equation factors are applied, and in simpleFoam the field factor of p (it relaxes no
    # other field). Any other field factor is not what the solver would do with it, so it is refused.
    for name, f in sol.get("relaxationFactors", {}).get("fields", {}).items():
        relaxed = ("p", "rho") + (("p_rgh",) if app in BUOYANT else ()) if app in COMPRESSIBLE else ("p",)
        if app == "rhoPimpleFoam" and name in ("p", "p.*", "pFinal"):      # pcEqn.H / pEqn.H: p.relax()
            continue
        if (transient or name not in relaxed) and float(_words(f)) != 1:
            out.append(("system/fvSolution", f"relaxationFactors fields {name}", _words(f),
                        1 if transient else "fields { p ... } only"))
    simple = {} if transient else sol.get("SIMPLE", {})
    if app in BUOYANT and not transient and "momentumPredictor" not in simple:
        out.append(("system/fvSolution", "SIMPLE momentumPredictor", "(no entry: yes)", "no"))
    for key, want in SIMPLE.items():
        if key == "momentumPredictor":
            want = app not in BUOYANT
        if key == "transonic" and app in COMPRESSIBLE and app not in BUOYANT:      # rhoSimpleFoam solves either form
            if _words(simple.get(key, "no")) in _TRUE:
                d = _words(lookup(S.get("divSchemes", {}), "div(phid,p)") or "")
                if d != "Gauss upwind":
                    out.append(("system/fvSchemes", "divSchemes div(phid,p)", d or "(no entry)", "Gauss upwind"))
            continue
        if key in simple and _words(simple[key]) not in (_TRUE if want else _FALSE):
            out.append(("system/fvSolution", f"SIMPLE {key}", _words(simple[key]), "yes" if want else "no"))
    n = _words(simple.get("nNonOrthogonalCorrectors", "0"))
    if not re.fullmatch(r"\d+", n):
        out.append(("system/fvSolution", "SIMPLE nNonOrthogonalCorrectors", n, "an integer >= 0"))
    if compressible:      # the density bounds of older cases are not written
        for key in ("rhoMin", "rhoMax"):
            if key in simple and _words(simple[key]) not in _FALSE:
                out.append(("system/fvSolution", f"SIMPLE {key}", _words(simple[key]), "no entry"))

    # An iteration count that the tolerance cannot end is a count of OpenFOAM's multigrid cycles. The pressure solve
    # here has another preconditioner, and at such a count it does less per iteration (conicalDiffuser diverges).
    for name in ("p", "pFinal") if transient else ("p",):
        d = lookup(sol.get("solvers", {}), name) or {}
        pre = d.get("preconditioner", "")
        gamg = "GAMG" in (_words(d.get("solver", "")), _words(pre.get("preconditioner", "") if isinstance(pre, dict) else pre))
        if gamg and "maxIter" in d and int(_words(d.get("minIter", "0"))) >= int(_words(d["maxIter"])):
            out.append(("system/fvSolution", f"solvers {name} maxIter", f"{_words(d['maxIter'])} with minIter {_words(d['minIter'])}",
                        "a GAMG pressure solve that ends on tolerance or relTol"))

    for f, name, typ, d in fv_options(case):
        c = d.get(f"{typ}Coeffs", d)
        mode = _words(c.get("selectionMode", d.get("selectionMode", "all")))
        if compressible:
            known = FVOPTIONS + FVOPTIONS_COMPRESSIBLE
        else:
            known = FVOPTIONS_TRANSIENT.get(app, FVOPTIONS[:1] + FVOPTIONS_INCOMPRESSIBLE) if transient else \
                FVOPTIONS + FVOPTIONS_INCOMPRESSIBLE
        if typ not in known:
            out.append((f, f"{name} type", typ, " | ".join(known) or f"no fvOption with {app}"))
        elif mode not in FVOPTION_SELECTION[typ]:
            out.append((f, f"{name} selectionMode", mode, " | ".join(FVOPTION_SELECTION[typ])))

    if transient and (case / "constant/MRFProperties").exists():      # the time derivative is not written in a rotating frame
        out += [("constant/MRFProperties", f"{name} cellZone", _words(z["cellZone"]), f"no active zone with {app}")
                for name, z in read_dict(case / "constant/MRFProperties").items()
                if isinstance(z, dict) and "cellZone" in z and active(z)]

    if (case / "system/controlDict").exists():
        out += [("system/controlDict", *r) for r in function_objects(control(case), case)[2]]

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

"""A case either solves what its dictionaries state or is refused by name.

Each row of ENTRIES edits one entry of the shipped pitzDaily case into something the solver does not implement and
requires SimpleFoam to refuse the case naming the file, the key and the value. Before ttfluid.solver.supported the
solver read past most of them and solved a different problem.
"""
import re
import shutil
from pathlib import Path

import pytest

from conftest import set_model
from ttfluid.solver import supported
from ttfluid.solver.simple import SimpleFoam

REPO = Path(__file__).parents[1]
SCHEMES, SOLUTION, TRANSPORT = "system/fvSchemes", "system/fvSolution", "constant/transportProperties"
CONTROL, FUNCS = "system/controlDict", "#includeFunc streamlines"
OPTION = "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n%s\n"
# (file, text to replace or None to write the file, replacement, key and value the refusal names[, SimpleFoam kwargs]);
# a tuple of texts and a tuple of replacements make several edits
ENTRIES = [
    (SCHEMES, "default         steadyState;", "default backward;", "ddtSchemes default backward"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default leastSquares;\n}\n\ndiv", "gradSchemes default leastSquares"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default cellMDLimited Gauss linear 1;\n}\n\ndiv",
     "gradSchemes default cellMDLimited Gauss linear 1"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default Gauss linear; grad(U) cellLimited Gauss linear 1.5;\n}\n\ndiv",
     "gradSchemes grad(U) cellLimited Gauss linear 1.5"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default Gauss linear; grad(p) cellMDLimited Gauss linear 1;\n}\n\ndiv",
     "gradSchemes grad(p) cellMDLimited Gauss linear 1"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default Gauss linear; limited cellMDLimited Gauss linear 1;\n}\n\ndiv",
     "gradSchemes limited cellMDLimited Gauss linear 1"),
    (SCHEMES, "default         Gauss linear;\n}\n\ndiv", "default Gauss linear; grad(U) cellLimited Gauss linear 1;\n}\n\ndiv",
     "gradSchemes grad(U) cellLimited Gauss linear 1", {"backend": "face"}),
    (SCHEMES, "bounded Gauss linearUpwind grad(U);", "bounded Gauss limitedLinearV;", "divSchemes div(phi,U) bounded Gauss limitedLinearV"),
    (SCHEMES, "bounded Gauss linearUpwind grad(U);", "bounded Gauss limitedLinear 1;", "divSchemes div(phi,U) bounded Gauss limitedLinear 1"),
    (SCHEMES, "bounded Gauss linearUpwind grad(U);", "bounded Gauss QUICK;", "divSchemes div(phi,U) bounded Gauss QUICK"),
    (SCHEMES, "bounded Gauss linearUpwind grad(U);", "bounded linearUpwind grad(U);", "divSchemes div(phi,U) bounded linearUpwind grad(U)"),
    (SCHEMES, "div(phi,k)      $turbulence;", "div(phi,k) bounded Gauss vanLeer;", "divSchemes div(phi,k) bounded Gauss vanLeer"),
    (SCHEMES, "div(phi,k)      $turbulence;", "div(phi,k) bounded Gauss linearUpwind;", "divSchemes div(phi,k) bounded Gauss linearUpwind"),
    (SCHEMES, "div(phi,omega)  $turbulence;", "div(phi,omega) bounded Gauss linearUpwindV grad(omega);",
     "divSchemes div(phi,omega) bounded Gauss linearUpwindV grad(omega)"),
    (SCHEMES, "div(phi,k)      $turbulence;", "", "divSchemes div(phi,k) none"),
    (SCHEMES, "div((nuEff*dev2(T(grad(U))))) Gauss linear;", "div((nuEff*dev2(T(grad(U))))) Gauss cubic;",
     "divSchemes div((nuEff*dev2(T(grad(U))))) Gauss cubic"),
    (SCHEMES, "default         Gauss linear corrected;", "default Gauss linear limited corrected 1.5;",
     "laplacianSchemes default Gauss linear limited corrected 1.5"),
    (SCHEMES, "default         Gauss linear corrected;", "default Gauss linear faceCorrected;", "laplacianSchemes default Gauss linear faceCorrected"),
    (SCHEMES, "default         Gauss linear corrected;", "default Gauss linear limited corrected;", "laplacianSchemes default Gauss linear limited corrected"),
    (SCHEMES, "default         Gauss linear corrected;", "default Gauss linear corrected; laplacian(nuEff,U) Gauss cubic corrected;",
     "laplacianSchemes laplacian(nuEff,U) Gauss cubic corrected"),
    (SCHEMES, "default         corrected;", "default limited -0.5;", "snGradSchemes default limited -0.5"),
    (SCHEMES, "default         corrected;", "default faceCorrected;", "snGradSchemes default faceCorrected"),
    (SCHEMES, "default         linear;", "default cubic;", "interpolationSchemes default cubic"),
    (SCHEMES, "method          meshWave;", "method Poisson;", "wallDist method Poisson"),
    (SOLUTION, "nNonOrthogonalCorrectors 0;", "nNonOrthogonalCorrectors -1;", "SIMPLE nNonOrthogonalCorrectors -1"),
    (SCHEMES, "default         Gauss linear corrected;", "default none; laplacian(nuEff,U) Gauss linear corrected;",
     "laplacianSchemes / snGradSchemes for p none"),
    (SOLUTION, "relaxationFactors\n{", "relaxationFactors\n{\n    fields { U 0.7; }", "relaxationFactors fields U 0.7"),
    (SOLUTION, "tolerance       1e-06;\n        relTol          0.1;", "minIter 2; maxIter 2;", "solvers p maxIter 2 with minIter 2"),
    (SOLUTION, "nNonOrthogonalCorrectors 0;", "nNonOrthogonalCorrectors 0; momentumPredictor no;", "SIMPLE momentumPredictor no"),
    (SOLUTION, "nNonOrthogonalCorrectors 0;", "nNonOrthogonalCorrectors 0; frozenFlow yes;", "SIMPLE frozenFlow yes"),
    ("system/fvOptions", None, OPTION % "momentumSource { type vectorSemiImplicitSource; selectionMode all; fields (U); }",
     "momentumSource type vectorSemiImplicitSource"),
    ("constant/fvOptions", None, OPTION % "porosity1 { type explicitPorositySource; explicitPorositySourceCoeffs { selectionMode all; } }",
     "porosity1 selectionMode all"),
    ("system/fvOptions", None, OPTION % "limitU { type velocityDampingConstraint; selectionMode cellZone; cellZone z; UMax 100; }",
     "limitU selectionMode cellZone"),
    (TRANSPORT, "transportModel  Newtonian;", "transportModel CrossPowerLaw;", "transportModel CrossPowerLaw"),
    (CONTROL, "application     simpleFoam;", "application rhoCentralFoam;", "application rhoCentralFoam"),
    (CONTROL, FUNCS, 'c { type coded; name c; codeExecute #{ mesh().lookupObjectRef<volVectorField>("U") *= 0.5; #}; }',
     "functions c type coded (lookupObjectRef)"),
    (CONTROL, FUNCS, "dt { type setTimeStep; deltaT 1; }", "functions dt type setTimeStep"),
    (CONTROL, FUNCS, "f { type timeActivatedFileUpdate; fileToUpdate fvSolution; }", "functions f type timeActivatedFileUpdate"),
    (CONTROL, FUNCS, "forces1 { type forces; patches (lowerWall); rhoInf $rhoRef; }", "functions forces1 undefined variable $rhoRef"),
    (CONTROL, FUNCS, 'x { #include "missing"\n }', "functions x #include missing"),
]


def _case(tmp_path, file=None, old=None, new=None):
    case = tmp_path / "pitzDaily"
    shutil.copytree(REPO / "cases" / "pitzDaily", case)
    if file is not None:
        f = case / file
        if old is None:
            f.write_text(new)
        else:
            text = f.read_text()
            for o, n in zip(*((old, new) if isinstance(old, tuple) else ((old,), (new,)))):
                assert text.count(o) == 1, (file, o)
                text = text.replace(o, n)
            f.write_text(text)
    return case


@pytest.mark.parametrize("entry", ENTRIES, ids=[f"{e[0]}: {e[3]}" for e in ENTRIES])
def test_unimplemented_entry_is_refused_by_name(tmp_path, entry):
    file, old, new, named = entry[:4]
    with pytest.raises(NotImplementedError, match=re.escape(f"{file}: {named}")):
        SimpleFoam(_case(tmp_path, file, old, new), **{"backend": "ell", **(entry[4] if len(entry) > 4 else {})})


def test_every_refusal_of_a_case_is_named_at_once(tmp_path):
    from ttfluid.solver.supported import Refused
    case = _case(tmp_path, SCHEMES, "default         steadyState;", "default backward;")
    f = case / SOLUTION
    f.write_text(f.read_text().replace("nNonOrthogonalCorrectors 0;", "nNonOrthogonalCorrectors 1; frozenFlow yes;"))
    with pytest.raises(Refused) as e:
        SimpleFoam(case)
    assert [x[:3] for x in e.value.entries] == [(SCHEMES, "ddtSchemes default", "backward"),
                                                (SOLUTION, "SIMPLE frozenFlow", "yes")]


@pytest.mark.parametrize("case", ["cases/pitzDaily", "tests/data/case_dicts/small/raw", "tests/data/case_dicts/occ/raw"])
def test_supported_cases_are_not_refused(case):
    from ttfluid.solver.supported import refusals
    assert refusals(REPO / case) == []


def test_what_openfoam_does_not_apply_is_not_refused(tmp_path):
    """An fvOption switched off, a divergence scheme found through `default`, and schemes of terms the solver never
    builds (div(phi,epsilon) with k-omega SST) are all fine, as they are in OpenFOAM."""
    case = _case(tmp_path, "system/fvOptions", None, OPTION % "off { type vectorSemiImplicitSource; active no; }")
    f = case / SCHEMES
    f.write_text(f.read_text().replace("default         none;", "default bounded Gauss upwind;")
                 .replace("div(phi,k)      $turbulence;", "").replace("div(phi,epsilon) $turbulence;", "div(phi,epsilon) Gauss LUST grad(epsilon);"))
    f.write_text(f.read_text().replace("linearUpwind grad(U);", "linearUpwind Gauss linear;"))     # names `Gauss`: default
    s = SimpleFoam(case, backend="ell")
    assert s.case.div_scheme("div(phi,k)") == (True, "upwind") and s.damping == []
    assert s.case.div_scheme("div(phi,U)") == (True, "linearUpwind")


def test_fused_gauss_is_read_as_gauss(tmp_path):
    """pitzDaily_fused's form: every `Gauss` written `fusedGauss`. The case loads with the schemes of the plain one,
    and a scheme that is refused under `Gauss` stays refused."""
    f = _case(tmp_path) / SCHEMES
    plain = SimpleFoam(f.parents[1], backend="ell").case.schemes
    f.write_text(f.read_text().replace("Gauss", "fusedGauss"))
    assert "fusedGauss" in f.read_text() and SimpleFoam(f.parents[1], backend="ell").case.schemes == plain
    f.write_text(f.read_text().replace("fusedGauss limitedLinear 1", "fusedGauss vanLeer"))
    with pytest.raises(supported.Refused, match="Gauss vanLeer"):
        SimpleFoam(f.parents[1], backend="ell")


def test_a_named_gradient_scheme_is_the_fields_own(tmp_path):
    """windAroundBuildings' form: `limited cellLimited Gauss linear 1` is a name, grad(U) and linearUpwind both take
    it. (The same name under linearUpwind while grad(U) stays `Gauss linear` is refused: the table above.)"""
    case = _case(tmp_path, SCHEMES, "default         Gauss linear;\n}\n\ndiv",
                 "default Gauss linear; limited cellLimited Gauss linear 1; grad(U) $limited; grad(k) $limited;\n}\n\ndiv")
    f = case / SCHEMES
    f.write_text(f.read_text().replace("linearUpwind grad(U);", "linearUpwind limited;"))
    s = SimpleFoam(case, backend="ell")
    assert s.ops.grad_limit == {"U": 1.0, "k": 1.0} and s.case.div_scheme("div(phi,U)") == (True, "linearUpwind")


def test_laplacian_default_none_with_every_term_named(tmp_path):
    """The conicalDiffuser's form: `default none` and one laplacian entry per field (with ones for fields the solver
    never builds) is not refused, and each field gets its own scheme."""
    case = _case(tmp_path, SCHEMES, "default         Gauss linear corrected;",
                 "default none; laplacian(nuEff,U) Gauss linear limited corrected 0.33; "
                 "laplacian((1|A(U)),p) Gauss linear corrected; laplacian(DkEff,k) Gauss linear uncorrected; "
                 "laplacian(DomegaEff,omega) Gauss linear corrected; laplacian(1,Phi) Gauss linear corrected;")
    s = SimpleFoam(case, backend="ell")
    assert (s.ops.lap_limit["U"], s.ops.lap_limit["p"], s.ops.lap_limit["k"]) == (0.33, None, 0.0)


def test_function_objects_that_only_write_are_skipped_by_name(tmp_path):
    """Sampling, images and profiling do not change the solution: they are named in one line and left out, also
    when their own includes and variables do not resolve here (windAroundBuildings takes a colour scheme from an
    OpenFOAM etc file), and so is `coded` that cannot write to the solver's state. A switched-off `abort` is not
    refused; the same unresolved variable outside `functions` refuses the case by file and variable."""
    funcs = ('#includeFunc streamlines\n probes1 { type probes; fields (p); probeLocations ((0 0 0)); }\n'
             ' img { type runTimePostProcessing; colours { ${../colourScheme/paraview}; } title "v${FOAM_API}"; }\n'
             ' prof { #includeEtc "caseDicts/profiling/parallel.cfg"\n detail 1; }\n off { type abort; enabled no; }\n'
             ' clock { type coded; name clock; codeExecute #{ Info<< mesh().time().elapsedClockTime() << endl; #}; }')
    case, lines = _case(tmp_path, CONTROL, FUNCS, funcs), []
    s = SimpleFoam(case, backend="ell", log=lines.append)
    assert lines[0] == ("system/controlDict function objects not run: streamlines (#includeFunc), probes1 (probes), "
                        "img (runTimePostProcessing), prof ((no type)), clock (coded)")
    assert s.case.control["endTime"] == ["2000"]
    f = case / CONTROL
    f.write_text(f.read_text().replace("endTime         2000;", "endTime $FOAM_API;"))
    with pytest.raises(supported.Refused, match=r"system/controlDict: variable \$FOAM_API") as e:
        SimpleFoam(case, backend="ell", log=lines.append)
    assert e.value.entries[0][:3] == ("system/controlDict", "variable", "$FOAM_API")


def _cavity(tmp_path, file, old, new):
    import shutil
    case = tmp_path / "cavity"
    shutil.copytree(REPO / "cases" / "cavity", case)
    f = case / file
    assert old is None or old in f.read_text(), (file, old)
    f.write_text(new if old is None else f.read_text().replace(old, new, 1))      # old None: a file the case lacks
    return case


TRANSIENT_ENTRIES = [
    (SCHEMES, "Euler;", "CrankNicolson 0.9;", "ddtSchemes default CrankNicolson 0.9"),
    (SCHEMES, "Euler;", "steadyState;", "ddtSchemes default steadyState"),
    (SCHEMES, "default         orthogonal;", "default         corrected;", "laplacianSchemes default Gauss linear orthogonal"),
    (SCHEMES, "Gauss linear orthogonal;", "Gauss linear limited 0.5;", "laplacianSchemes default Gauss linear limited 0.5"),
    ("system/fvSolution", "PISO\n", "relaxationFactors { fields { p 0.3; } }\nPISO\n", "relaxationFactors fields p 0.3"),
    ("constant/fvOptions", None, "porous { type explicitPorositySource; selectionMode cellZone; cellZone z; }",
     "porous type explicitPorositySource"),
    ("constant/MRFProperties", None, "MRF1 { cellZone rotor; active yes; origin (0 0 0); axis (0 0 1); omega 10; }",
     "MRF1 cellZone rotor"),
]


@pytest.mark.parametrize("entry", TRANSIENT_ENTRIES, ids=[e[3] for e in TRANSIENT_ENTRIES])
def test_transient_case_is_refused_by_name(tmp_path, entry):
    """The supported sets follow the application: icoFoam takes Euler or backward and refuses steadyState, and a case
    whose laplacian and snGrad schemes do not name the same implemented form is refused."""
    from ttfluid.solver.pimple import open_case
    file, old, new, named = entry
    with pytest.raises(NotImplementedError, match=re.escape(f"{file}: {named}")):
        open_case(_cavity(tmp_path, file, old, new), backend="ell")


def test_transient_tutorial_and_backward_are_not_refused(tmp_path):
    from ttfluid.solver.supported import refusals
    assert refusals(REPO / "cases" / "cavity") == []
    assert refusals(_cavity(tmp_path, SCHEMES, "Euler;", "backward;")) == []


def test_transient_laplacians_named_per_term(tmp_path):
    """preProcessing/createZeroDirectory/cavity's form: `default none` and one laplacian entry per term. The case
    opens with the scheme its terms name; a term without an entry is refused by its field."""
    from ttfluid.solver.pimple import open_case
    from ttfluid.solver.supported import refusals
    per_term = "default none; laplacian(nu,U) Gauss linear orthogonal; laplacian((1|A(U)),p) Gauss linear orthogonal;"
    case = _cavity(tmp_path, SCHEMES, "default         Gauss linear orthogonal;", per_term)
    assert refusals(case) == []
    s = open_case(case, backend="ell")
    assert set(s.ops.lap_limit.values()) == {"orthogonal"}
    f = case / SCHEMES
    f.write_text(f.read_text().replace(" laplacian((1|A(U)),p) Gauss linear orthogonal;", ""))
    assert [k for _, k, *_ in refusals(case)] == ["laplacianSchemes / snGradSchemes for p"]


def test_turb_on_final_iter_only_is_taken_where_the_solver_implements_it(tmp_path):
    """`turbOnFinalIterOnly no` corrects the turbulence model in every outer corrector: pimpleFoam does it on the
    host (the device program refuses it), pisoFoam and icoFoam ignore the key as OpenFOAM's pisoControl does."""
    from ttfluid.solver.pimple import PimpleFoam
    from ttfluid.solver.supported import refusals
    sol = "system/fvSolution"
    for app, section in (("pimpleFoam", "PIMPLE"), ("icoFoam", "PISO")):
        case = _cavity(tmp_path / app, "system/controlDict", "icoFoam", app)
        f = case / "system/fvSchemes"
        f.write_text(f.read_text().replace("div(phi,U)      Gauss linear;",
                                           "div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear;"))
        f = case / sol
        f.write_text(f.read_text() + f"\n{section} {{ nOuterCorrectors 2; nCorrectors 2; pRefCell 0; pRefValue 0; turbOnFinalIterOnly no; }}\n")
        assert [k for _, k, *_ in refusals(case) if "turbOnFinalIterOnly" in k] == []
        s = PimpleFoam(case, backend="ell", turbulence=False)
        assert s.turb_every_outer == (app == "pimpleFoam")
        assert s.program_refusals() == (["turbOnFinalIterOnly no"] if app == "pimpleFoam" else [])


@pytest.mark.parametrize("app", ["icoFoam", "pimpleFoam", "simpleFoam", "interFoam"])
def test_a_moving_mesh_is_refused_whatever_the_solver(tmp_path, app):
    """wingMotion2D_pimpleFoam's form: constant/dynamicMeshDict. Every solver here keeps its mesh, so the case is
    refused by the mesh class it names; `staticFvMesh` is the mesh the solvers have."""
    from ttfluid.solver.supported import refusals
    case = _cavity(tmp_path, "system/controlDict", "icoFoam", app)
    named = lambda: [(f, k, v) for f, k, v, _ in refusals(case) if f == "constant/dynamicMeshDict"]
    assert named() == []
    (case / "constant/dynamicMeshDict").write_text("dynamicFvMesh staticFvMesh;\n")
    assert named() == []
    (case / "constant/dynamicMeshDict").write_text("dynamicFvMesh dynamicMotionSolverFvMesh;\nsolver displacementLaplacian;\n")
    assert named() == [("constant/dynamicMeshDict", "dynamicFvMesh", "dynamicMotionSolverFvMesh")]


def test_abort_is_refused_only_once_its_file_exists(tmp_path):
    """OpenFOAM's abort object ends the run when its file appears; a case that has it and no such file loads."""
    from ttfluid.solver import supported
    case = _case(tmp_path, CONTROL, FUNCS, 'stop { type abort; } stop2 { type abort; file "<case>/ABORT"; }')
    assert supported.function_objects(supported.control(case), case)[1:] == ([("stop", "abort"), ("stop2", "abort")], [])
    assert [r[1] for r in supported.function_objects(supported.control(case))[2]] == ["abort", "abort"]
    (case / "ABORT").touch()
    assert [r[:3] for r in supported.refusals(case)] == [(CONTROL, "functions stop2 type", "abort")]
    (case / "ABORT").unlink()
    (case / "stop").touch()
    with pytest.raises(NotImplementedError, match=re.escape(f"{CONTROL}: functions stop type abort")):
        SimpleFoam(case, backend="ell")


def test_field_average_is_read_in_a_transient_case_and_must_resolve(tmp_path):
    """fieldAverage is computed by the transient solvers, so its entry has to resolve there; simpleFoam leaves it
    out by name like any other object that only writes."""
    from ttfluid.solver import supported
    fo = "avg { type fieldAverage; fields ( U { mean on; prime2Mean %s; base time; } ); }"
    case = _cavity(tmp_path, "system/controlDict", "writeCompression", "functions { %s }\nwriteCompression" % (fo % "off"))
    run, skipped, refused = supported.function_objects(supported.control(case))
    assert list(run) == ["avg"] and not skipped and not refused
    f = case / "system/controlDict"
    f.write_text(f.read_text().replace("prime2Mean off", "prime2Mean $missing"))
    assert [r[:3] for r in supported.refusals(case)] == [("system/controlDict", "functions avg", "undefined variable $missing")]
    f.write_text(re.sub(r"application\s+icoFoam", "application simpleFoam", f.read_text()))
    assert supported.function_objects(supported.control(case)) == ({}, [("avg", "fieldAverage")], [])


def test_orthogonal_schemes_are_read_per_field(tmp_path):
    """`orthogonal` reaches every field's laplacian and snGrad (1 / |d|, no correction: tests/test_nonorth.py holds it
    against OpenFOAM, and tests/test_transient.py the cavity that ships with it)."""
    case = _case(tmp_path, SCHEMES, "default         Gauss linear corrected;", "default Gauss linear orthogonal;")
    f = case / SCHEMES
    f.write_text(f.read_text().replace("default         corrected;", "default orthogonal;"))
    s, ref = SimpleFoam(case, backend="ell"), SimpleFoam(REPO / "cases" / "pitzDaily", backend="ell")
    assert set(s.ops.lap_limit.values()) == set(s.ops.sn_limit.values()) == {"orthogonal"}
    assert set(ref.ops.lap_limit.values()) == {None}


@pytest.mark.parametrize("model", ["kEpsilon", "realizableKE", "SpalartAllmaras", "laminar"])
def test_each_model_refuses_by_its_own_fields(tmp_path, model):
    """A model's own transported fields are checked and no other's: vanLeer on each is refused by name, and with it
    on k and omega instead only the models that convect k refuse."""
    from ttfluid.solver.supported import TRANSPORTED, refusals
    from ttfluid.solver.turbulence import MODELS
    assert {m: set(M.solves) for m, M in MODELS.items()} == {m: set(v) for m, v in TRANSPORTED.items()}
    case = _case(tmp_path)
    set_model(case, model)
    own = TRANSPORTED.get(model, ())
    assert refusals(case, transported=("U",) + own) == []
    f = case / SCHEMES
    stock = f.read_text()
    f.write_text(stock.replace("turbulence      bounded Gauss limitedLinear 1;", "turbulence bounded Gauss vanLeer;"))
    assert stock != f.read_text()
    if own:
        with pytest.raises(NotImplementedError, match=re.escape(f"divSchemes div(phi,{own[-1]}) bounded Gauss vanLeer")):
            SimpleFoam(case, backend="ell")
    else:
        SimpleFoam(case, backend="ell")
    f.write_text(stock.replace("div(phi,k)      $turbulence;", "div(phi,k) bounded Gauss vanLeer;")
                 .replace("div(phi,omega)  $turbulence;", "div(phi,omega) bounded Gauss vanLeer;"))
    assert [r[1] for r in refusals(case, transported=("U",) + own)] == ["divSchemes div(phi,k)"] * ("k" in own)


def test_a_capped_pressure_solve_that_can_end_on_tolerance_is_not_refused(tmp_path):
    from ttfluid.solver.supported import refusals
    case = _case(tmp_path, SOLUTION, "relTol          0.1;\n        smoother        GaussSeidel;",
                 "relTol 0.1; minIter 1; maxIter 50;\n        smoother        GaussSeidel;")
    assert refusals(case) == []


def test_a_start_time_other_than_zero_is_refused(tmp_path):
    """icoFoam/cavity/cavityClipped's form: startTime 0.5 with the fields mapFields wrote into 0.5/. The fields are
    read from 0/, so that start is refused rather than replaced by another."""
    from ttfluid.solver.supported import refusals
    case = _cavity(tmp_path, "system/controlDict", "startTime       0;", "startTime       0.5;")
    assert ("system/controlDict", "startTime", "0.5") in [e[:3] for e in refusals(case)]
    f = case / "system/controlDict"
    f.write_text(f.read_text().replace("startTime       0.5;", "startTime       0;"))
    assert [e for e in refusals(case) if e[0] == "system/controlDict"] == []
    f.write_text(f.read_text().replace("startFrom       startTime;", "startFrom       latestTime;"))
    assert [e for e in refusals(case) if e[0] == "system/controlDict"] == []          # 0/ alone: the latest is the start
    (case / "0.005").mkdir()
    assert ("system/controlDict", "startFrom", "latestTime with 0.005/") in [e[:3] for e in refusals(case)]

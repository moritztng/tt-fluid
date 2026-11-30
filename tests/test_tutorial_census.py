"""The tutorial census names the first feature a case needs that the solver lacks, and passes only what loads."""
import re
import shutil
from pathlib import Path

import pytest

from ttfluid.tools import tutorial_census as tc

PITZ = Path(__file__).resolve().parents[1] / "cases" / "pitzDaily"


def _sub(path, pattern, repl):
    text, n = re.subn(pattern, repl, path.read_text(), count=1)
    assert n == 1, (path, pattern)
    path.write_text(text)


@pytest.fixture
def case(tmp_path):
    return Path(shutil.copytree(PITZ, tmp_path / "pitzDaily"))


def test_shipped_case_loads(case):
    r = tc.census(case)
    assert r["verdict"] == "PASS" and r["unsupported"] == []
    assert r["solver"] == "simpleFoam" and r["model"] == "RAS kOmegaSST"


@pytest.mark.parametrize("model", ["kEpsilon", "realizableKE", "SpalartAllmaras"])
def test_no_turbulence_model_of_the_solver_is_named_missing(case, model):
    _sub(case / "constant/turbulenceProperties", r"RASModel(\s+)kOmegaSST", rf"RASModel\1{model}")
    r = tc.census(case)
    assert r["model"] == f"RAS {model}" and r["unsupported"] == []
    # the case has no div(phi,nuTilda) scheme, which the solver's own load reports
    assert r["verdict"] == "PASS" or (model == "SpalartAllmaras" and r["verdict"].startswith("load: Refused: system/fvSchemes: divSchemes div(phi,nuTilda) none"))


def test_a_transient_les_case_is_not_named_missing(case):
    """pisoFoam with Smagorinsky and Euler: nothing the pattern check names (the solver's own load judges the rest)."""
    _sub(case / "system/controlDict", r"application\s+simpleFoam", "application pisoFoam")
    _sub(case / "system/fvSchemes", r"default(\s+)steadyState", r"default\1Euler")
    (case / "constant/turbulenceProperties").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\n"
        "simulationType LES;\nLES { LESModel Smagorinsky; turbulence on; delta cubeRootVol; }\n")
    f = tc.features(case)
    assert f["solver"] == "pisoFoam" and f["model"] == "LES Smagorinsky"
    assert [u for u in tc.unsupported(f) if u[0] in ("solver", "model", "scheme")] == []
    _sub(case / "system/fvSchemes", r"default(\s+)Euler", r"default\1CrankNicolson 0.9")
    assert ("scheme", "ddt CrankNicolson 0.9") in tc.unsupported(tc.features(case))
    _sub(case / "system/controlDict", r"application\s+pisoFoam", "application simpleFoam")
    assert ("scheme", "ddt CrankNicolson 0.9") in tc.unsupported(tc.features(case))
    _sub(case / "system/fvSchemes", r"default(\s+)CrankNicolson 0.9", r"default\1Euler")     # Euler in a steady case
    assert not [u for u in tc.unsupported(tc.features(case)) if u[0] == "scheme"]


BREAK = {       # one edit to the passing case -> the verdict it must turn into
    "solver": ("system/controlDict", r"application\s+simpleFoam", "application rhoCentralFoam", "solver: rhoCentralFoam"),
    "model": ("constant/turbulenceProperties", r"RASModel(\s+)kOmegaSST", r"RASModel\1LRR", "model: RAS LRR"),
    "patch": ("constant/polyMesh/boundary", r"type(\s+)patch;", r"type\1cyclicAMI;", "patch: cyclicAMI"),
    "bc": ("0/U", r"type(\s+)fixedValue;", r"type\1codedFixedValue;", "bc: codedFixedValue"),
    "scheme": ("system/fvSchemes", r"linearUpwind grad\(U\)", "QUICK", "scheme: div QUICK"),
    "laplacian": ("system/fvSchemes", r"Gauss linear corrected", "Gauss linear limited corrected", "scheme: laplacian Gauss linear limited corrected"),
}


@pytest.mark.parametrize("kind", BREAK)
def test_one_missing_feature_is_named(case, kind):
    file, pattern, repl, verdict = BREAK[kind]
    _sub(case / file, pattern, repl)
    r = tc.census(case)
    assert r["verdict"] == verdict and r["unsupported"] == [verdict]


def test_a_scheme_with_a_number_is_not_named_missing(case):
    """`limited corrected 0.33` and `cellLimited Gauss linear 1` are the solver's; the same words around a
    coefficient that is no number, or cellMDLimited, are named."""
    _sub(case / "system/fvSchemes", r"Gauss linear corrected", "Gauss linear limited corrected 0.33")
    _sub(case / "system/fvSchemes", r"default(\s+)corrected;", r"default\1limited corrected 0.33;")
    _sub(case / "system/fvSchemes", r"default(\s+)Gauss linear;", r"default\1cellLimited Gauss linear 1;")
    assert tc.census(case)["verdict"] == "PASS"
    _sub(case / "system/fvSchemes", r"cellLimited Gauss linear 1;", "cellMDLimited Gauss linear 1;")
    assert tc.census(case)["verdict"] == "scheme: grad cellMDLimited Gauss linear 1"


def test_an_fvoption_is_named_and_mrf_and_porosity_are_not(case):
    (case / "system/fvOptions").write_text("porous\n{\n    type explicitPorositySource;\n    active yes;\n}\n"
                                           "disk\n{\n    type actuationDiskSource;\n    active yes;\n}\n")
    (case / "constant/MRFProperties").write_text("MRF1\n{\n    cellZone rotor;\n    active yes;\n}\n")
    assert tc.census(case)["unsupported"] == ["fvOption: actuationDiskSource"]


def test_unbuilt_mesh_is_not_a_pass(case):
    shutil.rmtree(case / "constant/polyMesh")
    assert tc.census(case)["verdict"] == "mesh: blockMesh"


@pytest.mark.parametrize("name", ["0.orig", "0.org", "0_orig"])
def test_fields_are_read_from_the_unbuilt_zero_directory(case, name):
    """A case that keeps its fields in 0.orig, 0.org or 0_orig until Allrun copies them still has them checked."""
    (case / "0").rename(case / name)
    _sub(case / name / "U", r"type(\s+)fixedValue;", r"type\1codedFixedValue;")
    assert tc.census(case)["verdict"] == "bc: codedFixedValue"


def test_a_feature_the_census_misses_still_fails_the_load(case, monkeypatch):
    """With the patch check switched off, a cyclicAMI case must still not pass: the solver itself refuses it."""
    _sub(case / "constant/polyMesh/boundary", r"type(\s+)patch;", r"type\1cyclicAMI;")
    _sub(case / "0/U", r"type(\s+)fixedValue;", r"type\1cyclicAMI;")
    monkeypatch.setattr(tc, "PATCHES", tc.PATCHES | {"cyclicAMI"})
    assert tc.census(case)["verdict"].startswith("load: ")


CAVITY = PITZ.parent / "cavity"


def test_a_transient_case_is_listed_and_loaded_by_its_own_solver(tmp_path, capsys):
    """The shipped icoFoam case gets a verdict line, and the load is PimpleFoam's: without its PISO block it fails."""
    case = Path(shutil.copytree(CAVITY, tmp_path / "cavity"))
    tc.main([str(case)])
    assert capsys.readouterr().out.startswith("PASS")       # its `Gauss linear orthogonal` laplacian is the solver's
    _sub(case / "system/fvSchemes", r"Gauss linear orthogonal", "Gauss linear limited corrected 1")
    assert tc.census(case)["verdict"] == "scheme: laplacian Gauss linear limited corrected 1"
    _sub(case / "system/fvSchemes", r"Gauss linear limited corrected 1", "Gauss linear orthogonal")
    _sub(case / "system/fvSolution", r"\bPISO\b", "SIMPLE")
    assert tc.census(case)["verdict"].startswith("load: ")


def test_one_case_is_listed_whatever_its_solver(case, capsys):
    _sub(case / "system/controlDict", r"application\s+simpleFoam", "application rhoCentralFoam")
    tc.main([str(case)])
    assert capsys.readouterr().out.startswith("solver: rhoCentralFoam")


def test_gaps_counts_what_one_feature_alone_unblocks():
    res = {"a": {"solver": "simpleFoam", "unsupported": ["model: RAS kEpsilon"]},
           "b": {"solver": "simpleFoam", "unsupported": ["model: RAS kEpsilon", "patch: cyclic"]},
           "c": {"solver": "pimpleFoam", "unsupported": ["solver: pimpleFoam"]}}
    res = {k: r for k, r in res.items() if r["solver"] == "simpleFoam"}
    assert tc.gaps(res) == [("model: RAS kEpsilon", 1, 2), ("patch: cyclic", 0, 1)]
    assert tc.plan(res) == [("model: RAS kEpsilon", 1, 1), ("patch: cyclic", 1, 2)]


AEROFOIL = PITZ.parents[1] / "tests" / "data" / "aerofoilNACA0012"


def test_a_compressible_case_passes_and_its_gaps_are_named(tmp_path):
    """rhoSimpleFoam's aerofoilNACA0012 loads; a model without the density-weighted form and a thermophysical model
    the solver lacks are each named."""
    case = Path(shutil.copytree(AEROFOIL, tmp_path / "aerofoil"))
    assert tc.census(case)["verdict"] == "PASS"
    _sub(case / "constant/turbulenceProperties", r"RASModel(\s+)kOmegaSST", r"RASModel\1realizableKE")
    assert tc.census(case)["verdict"] == "model: RAS realizableKE"
    _sub(case / "constant/turbulenceProperties", r"RASModel(\s+)realizableKE", r"RASModel\1kOmegaSST")
    _sub(case / "constant/thermophysicalProperties", r"transport(\s+)const", r"transport\1polynomial")
    v = tc.census(case)["verdict"]
    assert v.startswith("load: ") and "polynomial" in v


def test_a_setups_tutorial_is_one_case_per_setup_and_never_common_alone(case, tmp_path):
    """bump2D's layout: `common` holds the mesh and U, p; each setup brings its model and that model's fields. Read
    alone, `common` has no turbulenceProperties and would pass as a laminar case."""
    orig = tmp_path / "bump" / "setups.orig"
    common = Path(shutil.copytree(case, orig / "common"))
    for name, model in (("kOmegaSST", "kOmegaSST"), ("LRR", "LRR")):
        (orig / name / "constant").mkdir(parents=True)
        (common / "constant/turbulenceProperties").rename(orig / name / "constant/turbulenceProperties")
        shutil.copy(orig / name / "constant/turbulenceProperties", common / "constant/turbulenceProperties")
        _sub(orig / name / "constant/turbulenceProperties", r"RASModel\s+\w+", f"RASModel {model}")
        (orig / name / "0.orig").mkdir()
    (common / "constant/turbulenceProperties").unlink()
    for f in ("k", "omega", "nut"):
        (common / "0" / f).rename(orig / "kOmegaSST/0.orig" / f)
    assert tc.census(common)["model"] == "laminar"                      # what the count must not be taken on
    res = tc.run(tmp_path / "bump")
    assert {k: r["verdict"] for k, r in res.items()} == {"setups.orig/LRR": "model: RAS LRR",
                                                         "setups.orig/kOmegaSST": "PASS"}
    assert {"U", "k", "omega", "nut"} <= set(res["setups.orig/kOmegaSST"]["bcs"])       # common's and the setup's

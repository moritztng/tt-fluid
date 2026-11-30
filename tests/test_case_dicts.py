"""The real HPC_motorbike Small and occDrivAer dictionaries parse as OpenFOAM v2412 reads them.

Truth (tests/data/case_dicts/<case>/), made with OpenFOAM v2412:
  expanded/<f>  `foamDictionary -expand` of each raw dict (includes, #includeEtc, $macros, #eval resolved)
  types.json    per-patch boundary type of U p k omega nut after GeometricBoundaryField::readField: the raw 0/ fields
                decomposed (decomposePar, 1 domain) on a 1-cell mesh carrying the case's real patch list and groups
raw/ holds the case dicts unmodified (polyMesh/boundary only, no mesh).
"""
import json
from pathlib import Path

import pytest

from ttfluid.solver import foamio  # noqa: E402
from ttfluid.solver.fields import _entry_key  # noqa: E402
from ttfluid.solver.mesh import Patch  # noqa: E402

DATA = Path(__file__).parent / "data" / "case_dicts"
CASES = {"small": "0.org", "occ": "0.orig"}
FIELDS = ("U", "p", "k", "omega", "nut")
# internalField as decomposePar wrote it (full precision; foamDictionary prints 6 digits): the #eval results
INTERNAL = {("occ", "k"): 0.01533527281494, ("occ", "omega"): 203.5205416714001, ("occ", "nut"): 7.535e-05}
SYSTEM = ("system/fvSolution", "system/fvSchemes", "system/controlDict", "constant/transportProperties",
          "constant/turbulenceProperties")


def _norm(v):
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    out = []
    for t in v:
        try:
            out.append(float(t))
        except ValueError:
            out.append(t.strip('"'))
    return out


def _same(a, b, path=""):
    if isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict), path
        assert list(a) == list(b) or set(a) == set(b), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
        return
    assert len(a) == len(b), f"{path}: {a} vs {b}"
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float):
            assert x == pytest.approx(y, rel=1e-12, abs=0), f"{path}: {a} vs {b}"
        else:
            assert x == y, f"{path}: {a} vs {b}"


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("field", FIELDS)
def test_field_dict_matches_foamDictionary_expand(case, field):
    raw = foamio.read_dict(DATA / case / "raw" / CASES[case] / field, case=DATA / case / "raw")
    ref = foamio.read_dict(DATA / case / "expanded" / field)
    if (case, field) in INTERNAL:
        assert float(raw["internalField"][1]) == pytest.approx(INTERNAL[case, field], rel=1e-14)
        ref["internalField"] = raw["internalField"]
        for e in ref["boundaryField"].values():     # value $internalField, printed at 6 digits
            if e.get("value") == ["uniform", "%g" % INTERNAL[case, field]]:
                e["value"] = raw["internalField"]
    for k in ("dimensions", "internalField", "boundaryField"):
        _same(_norm(raw[k]), _norm(ref[k]), f"{case}/{field}/{k}")
    assert raw["boundaryField"].patterns == ref["boundaryField"].patterns


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", SYSTEM)
def test_case_dict_matches_foamDictionary_expand(case, name):
    raw = foamio.read_dict(DATA / case / "raw" / name, case=DATA / case / "raw")
    ref = foamio.read_dict(DATA / case / "expanded" / Path(name).name)
    for d in (raw, ref):
        d.pop("functions", None)      # function objects (#includeFunc) are not part of the solve
    _same(_norm(raw), _norm(ref), f"{case}/{name}")


@pytest.mark.parametrize("case", CASES)
def test_patch_bc_resolution_matches_openfoam(case):
    patches = [Patch(n, d["type"], d["startFace"], d["nFaces"], dict=d)
               for n, d in foamio.read_boundary(DATA / case / "raw/constant/polyMesh/boundary")]
    truth = json.loads((DATA / case / "types.json").read_text())
    n = 0
    for f in FIELDS:
        fld = foamio.read_field(DATA / case / "raw" / CASES[case] / f)
        for p in patches:
            if p.type == "empty":
                continue
            e = fld["boundary"][_entry_key(fld["boundary"], p)]
            assert e["type"] == truth[f][p.name], f"{case} {f} {p.name}: {e['type']} vs {truth[f][p.name]}"
            n += 1
    assert n == len(FIELDS) * len([p for p in patches if p.type != "empty"])


def test_verbatim_code_block():
    """#{ ... #} is one verbatim token (coded function objects), braces and ';' inside do not leak into the dict."""
    from ttfluid.solver.foamio import parse_dict_text
    d = parse_dict_text('f { a { type coded; codeData #{ int x; struct s { int y; }; #}; } b { type forces; n 2; } }')
    assert list(d["f"]) == ["a", "b"] and d["f"]["b"]["n"] == ["2"]
    assert d["f"]["a"]["codeData"] == ["#{ int x; struct s { int y; }; #}"]


def test_dictionary_named_in_a_list_entry_is_merged():
    """`U { $meanOnly; }` inside a list (rhoSimpleFoam/gasMixing/injectorPipe): the entries of meanOnly, in place."""
    d = foamio.parse_dict_text("meanOnly { mean on; base time; } fields ( U { $meanOnly; } p { $meanOnly; window 2; } );")
    assert d["fields"] == "( U { mean on ; base time ; } p { mean on ; base time ; window 2 ; } )".split()
    with pytest.raises(ValueError, match="dictionary used as a value"):
        foamio.parse_dict_text("a { b 1; } c $a 2;")


def test_refuses_other_turbulence_models(tmp_path):
    """A case that asks for a model tt-fluid does not implement is refused, not silently run as another one."""
    import shutil

    from ttfluid.solver.simple import SimpleFoam
    case = tmp_path / "pitzDaily"
    shutil.copytree(Path(__file__).parents[1] / "cases" / "pitzDaily", case)
    tp = case / "constant" / "turbulenceProperties"
    tp.write_text(tp.read_text().replace("kOmegaSST", "LRR"))
    with pytest.raises(NotImplementedError, match="constant/turbulenceProperties: model LRR") as e:
        SimpleFoam(case)
    assert e.value.entries[0][:3] == ("constant/turbulenceProperties", "model", "LRR")


def test_dictionary_merge_without_semicolon():
    """`Phi { $p }` (HPC conicalDiffuser fvSolution): OpenFOAM merges the dictionary p in, semicolon or not."""
    from ttfluid.solver.foamio import parse_dict_text
    for text in ("s { p { solver PCG; maxIter 2; }; Phi { $p }; U { solver smooth; }; }",
                 "s { p { solver PCG; maxIter 2; } Phi { $p } U { solver smooth; } }",
                 "s { p { solver PCG; maxIter 2; } Phi { $p; } U { solver smooth; } }"):
        d = parse_dict_text(text)["s"]
        assert dict(d["Phi"]) == dict(d["p"]) and d["U"]["solver"] == ["smooth"]


def test_scoped_parent_variable_and_bare_merge(tmp_path):
    """simpleCar's ${../forceCoeffs1/CofR} and windAroundBuildings' ${_plane} without a semicolon, with a stray ';'
    after a closing brace: values as `foamDictionary -expand` of OpenFOAM v2412 prints them."""
    f = tmp_path / "controlDict"
    f.write_text("""_plane { type plane; normal (1 0 0); }
a
{
    first { CofR (3.5 0 0); }
    second { CofR ${../first/CofR}; lRef 2; }
    p1 { ${_plane} point (1 2 3); }
    p2 { $_plane; point (4 5 6); };
}
#remove _plane
""")
    a = foamio.read_dict(f)["a"]
    assert a["second"]["CofR"] == ["(", "3.5", "0", "0", ")"] and a["second"]["lRef"] == ["2"]
    for name, point in (("p1", ["(", "1", "2", "3", ")"]), ("p2", ["(", "4", "5", "6", ")"])):
        assert dict(a[name]) == {"type": ["plane"], "normal": ["(", "1", "0", "0", ")"], "point": point}


def test_eval_in_a_verbatim_string_and_degrees():
    """`#eval "#{ 1.0/3.0 * 180 #}"` (pimpleFoam/LES/planeChannel) and degToRad (pimpleFoam/LES/NACA4412)."""
    d = foamio.parse_dict_text('a #eval "#{ 1.0/3.0 * 180 #}"; b #eval{ degToRad(180) };')
    assert float(d["a"][0]) == 60.0 and abs(float(d["b"][0]) - 3.141592653589793) < 1e-15


def test_unknown_patch_field_type_is_refused_by_name(tmp_path):
    """pimpleFoam/RAS/TJunction asks for uniformTotalPressure: the file, the patch and the type, not a KeyError."""
    import shutil

    from ttfluid.solver import supported
    from ttfluid.solver.simple import SimpleFoam
    case = tmp_path / "pitzDaily"
    shutil.copytree(Path(__file__).parents[1] / "cases" / "pitzDaily", case)
    f = case / "0" / "p"
    f.write_text(f.read_text().replace("zeroGradient", "uniformTotalPressure", 1))
    with pytest.raises(supported.Refused) as e:
        SimpleFoam(case)
    assert e.value.entries[0][0] == "0/p" and e.value.entries[0][2] == "uniformTotalPressure"


def test_field_files_as_three_tutorials_write_them(tmp_path):
    """snappyHexMesh/addLayersToFaceZone writes dimensions by unit name, atmDownstreamDevelopment keeps variables
    beside the patches of boundaryField, and turbulentFlatPlate's k-epsilon setup asks epsilonWallFunction for
    lowReCorrection: all three are read as OpenFOAM reads them; a blending other than stepwise is refused by file,
    patch and key."""
    import shutil

    from ttfluid.solver import supported
    from ttfluid.solver.simple import SimpleFoam
    assert foamio._dimensions(["[", "m^2/s^2", "]"]) == foamio._dimensions("[ 0 2 -2 0 0 0 0 ]".split())
    assert foamio._dimensions(["[", "m", "s^-1", "]"]) == [0, 1, -1, 0, 0, 0, 0]
    assert foamio._dimensions(["[", "kg/m/s^2", "]"]) == [1, -1, -2, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="furlong"):
        foamio._dimensions(["[", "furlong", "]"])
    case = tmp_path / "pitzDaily"
    shutil.copytree(Path(__file__).parents[1] / "cases" / "pitzDaily", case)
    p, eps = case / "0" / "p", case / "0" / "epsilon"
    plain = foamio.read_field(p)
    p.write_text(p.read_text().replace("[0 2 -2 0 0 0 0]", "[m^2/s^2]").replace("boundaryField\n{", "boundaryField\n{\n    kappa 0.4;"))
    named = foamio.read_field(p)
    assert "[m^2/s^2]" in p.read_text() and "kappa 0.4;" in p.read_text()
    assert named["dimensions"] == plain["dimensions"] and list(named["boundary"]) == list(plain["boundary"])
    from conftest import set_model
    set_model(case, "kEpsilon")
    SimpleFoam(case)
    eps.write_text(eps.read_text().replace("epsilonWallFunction;", "epsilonWallFunction; lowReCorrection on;", 1))
    s = SimpleFoam(case)
    assert sorted(b.low for b in s.turb.epsilon.bc.values() if hasattr(b, "low")) == [False, True]
    eps.write_text(eps.read_text().replace("stepwise;", "max;", 1))      # OpenFOAM wrote the default out
    with pytest.raises(supported.Refused) as e:
        SimpleFoam(case)
    assert e.value.entries[0][0] == "0/epsilon" and e.value.entries[0][1].endswith(" blending")


def test_a_coupled_solve_states_one_tolerance_per_component():
    from ttfluid.solver.simple import _scalar
    assert _scalar(["(", "1e-05", "1e-05", "1e-05", ")"]) == 1e-5 and _scalar(["0.1"]) == 0.1 and _scalar(None, 2.0) == 2.0
    with pytest.raises(NotImplementedError, match="per component"):
        _scalar(["(", "1e-05", "1e-06", "1e-05", ")"])


def test_include_case_tags(tmp_path):
    """#include "<constant>/..." and "<system>/..." (rhoPimpleFoam/RAS/annularThermalMixer) resolve under the case."""
    (tmp_path / "constant").mkdir()
    (tmp_path / "0").mkdir()
    (tmp_path / "constant" / "caseSettings").write_text("val 42;\n")
    f = tmp_path / "0" / "p"
    f.write_text('#include "<constant>/caseSettings"\nx $val;\n')
    d = foamio.read_dict(f, case=tmp_path)
    assert d["x"] == ["42"]

